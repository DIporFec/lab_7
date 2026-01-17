import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_device(x, device):
    return x.to(device)


def make_dataloaders(X_train, y_train, X_val, y_val, batch_size=32, seq_mode=False):
    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xva = torch.tensor(X_val, dtype=torch.float32)
    yva = torch.tensor(y_val, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_regressor(
        model,
        train_loader,
        val_loader,
        epochs=200,
        lr=1e-3,
        weight_decay=0.0,
        device=None,
        patience=20
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()

    best_val = float("inf")
    best_state = None
    wait = 0

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_losses.append(loss.item())

        tr = float(np.mean(train_losses))
        va = float(np.mean(val_losses))
        history["train_loss"].append(tr)
        history["val_loss"].append(va)

        if va < best_val - 1e-6:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, X, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    yhat = model(Xt).detach().cpu().numpy()
    return yhat


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": rmse,
        "MAE": float(mae),
        "R2": float(r2)
    }


def recursive_forecast_1d(model, last_window, steps, device=None, seq_mode=False):
    w = np.array(last_window, dtype=np.float32).copy()
    out = []
    for _ in range(steps):
        if seq_mode:
            X = w.reshape(1, -1, 1)
        else:
            X = w.reshape(1, -1)
        yhat = predict(model, X, device=device)[0]
        out.append(float(yhat))
        w = np.roll(w, -1)
        w[-1] = yhat
    return np.array(out, dtype=np.float32)
