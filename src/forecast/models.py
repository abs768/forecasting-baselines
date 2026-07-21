"""
Forecasting models with a common fit/predict interface. Every model predicts
the next-day CLOSE level so their RMSE is directly comparable to the naive
random-walk baseline. The learned models forecast the stationary next-day
RETURN and reconstruct the level as today_close * (1 + pred_ret).
"""
import numpy as np

from src.forecast import features


class NaiveModel:
    """Random walk: tomorrow's close = today's close (predicted return = 0)."""
    name = "naive"

    def fit(self, train):
        return self

    def predict(self, test):
        return test["close"].to_numpy(float)


class MovingAverageModel:
    """Baseline: predict tomorrow's close = trailing 5-day mean (reconstructed)."""
    name = "moving_avg"

    def fit(self, train):
        return self

    def predict(self, test):
        # MA5 level recovered from close and the ma_ratio5 feature.
        return (test["close"] / (1.0 + test["ma_ratio5"])).to_numpy(float)


class _ReturnRegressor:
    """Shared logic: learn next-day return from features, reconstruct the level."""

    def __init__(self):
        self.model = None
        self.mu = None
        self.sd = None

    def _standardize_fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        return (X - self.mu) / self.sd

    def _standardize(self, X):
        return (X - self.mu) / self.sd

    def predict(self, test):
        X = self._standardize(test[features.FEATURE_COLS].to_numpy(float))
        pred_ret = self.model.predict(X)
        return test["close"].to_numpy(float) * (1.0 + pred_ret)


class LinearModel(_ReturnRegressor):
    name = "linear"

    def fit(self, train):
        from sklearn.linear_model import Ridge
        X = self._standardize_fit(train[features.FEATURE_COLS].to_numpy(float))
        y = train["target_ret"].to_numpy(float)
        self.model = Ridge(alpha=1.0).fit(X, y)
        return self


class XGBoostModel(_ReturnRegressor):
    name = "xgboost"

    def fit(self, train):
        X = self._standardize_fit(train[features.FEATURE_COLS].to_numpy(float))
        y = train["target_ret"].to_numpy(float)
        # Prefer XGBoost; fall back to sklearn gradient boosting if the native
        # XGBoost library can't load (e.g. OpenMP/libomp missing).
        try:
            from xgboost import XGBRegressor
            self.model = XGBRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, n_jobs=4, verbosity=0,
            )
            self.model.fit(X, y)
        except Exception:
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.model = HistGradientBoostingRegressor(
                max_iter=200, max_depth=4, learning_rate=0.05)
            self.model.fit(X, y)
        return self


class LSTMModel(_ReturnRegressor):
    """Small LSTM over per-ticker feature sequences; predicts next-day return."""
    name = "lstm"

    def __init__(self, seq_len=10, hidden=32, epochs=6, seed=0):
        super().__init__()
        self.seq_len = seq_len
        self.hidden = hidden
        self.epochs = epochs
        self.seed = seed

    def _make_sequences(self, df):
        Xs, ys, keys = [], [], []
        for tk, g in df.groupby("ticker"):
            feats = self._standardize(g[features.FEATURE_COLS].to_numpy(float))
            rets = g["target_ret"].to_numpy(float)
            for i in range(self.seq_len, len(g)):
                Xs.append(feats[i - self.seq_len:i])
                ys.append(rets[i])
                keys.append(g.index[i])
        return np.asarray(Xs, np.float32), np.asarray(ys, np.float32), keys

    def fit(self, train):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        self._standardize_fit(train[features.FEATURE_COLS].to_numpy(float))
        X, y, _ = self._make_sequences(train)
        if len(X) == 0:
            self.model = None
            return self

        self._net = nn.Sequential()  # placeholder attr to satisfy interface
        net = _LSTMNet(len(features.FEATURE_COLS), self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y).unsqueeze(1)
        net.train()
        bs = 512
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = loss_fn(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        self._net = net.eval()
        return self

    def predict(self, test):
        import torch
        preds_close = test["close"].to_numpy(float).copy()
        if getattr(self, "_net", None) is None:
            return preds_close  # fall back to naive if untrained
        pred_ret = np.zeros(len(test))
        row_pos = {idx: i for i, idx in enumerate(test.index)}
        X, _, keys = self._make_sequences(test)
        if len(X) > 0:
            with torch.no_grad():
                out = self._net(torch.from_numpy(X)).squeeze(1).numpy()
            for k, r in zip(keys, out):
                pred_ret[row_pos[k]] = r
        return test["close"].to_numpy(float) * (1.0 + pred_ret)


def _LSTMNet(n_features, hidden):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return Net()


ALL_MODELS = [NaiveModel, MovingAverageModel, LinearModel, XGBoostModel, LSTMModel]
