import glob
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------- 1. merge chunks ----------
def load_all_chunks(data_dir):
    xs, ys, env_ids, steps = [], [], [], []

    files = sorted(glob.glob(os.path.join(data_dir, "predictor_chunk_*.pt")))
    print(f"found {len(files)} chunk files")
    print(f"search path = {os.path.abspath(data_dir)}")

    if len(files) == 0:
        raise FileNotFoundError(f"No predictor_chunk_*.pt found in: {os.path.abspath(data_dir)}")

    for f in files:
        payload = torch.load(f, map_location="cpu")
        xs.append(payload["X"].float())        # (n, 5, 3)
        ys.append(payload["Y"].float())        # (n, 3, 3)
        env_ids.append(payload["env_id"].long())
        steps.append(payload["step"].long())

    X = torch.cat(xs, dim=0)
    Y = torch.cat(ys, dim=0)
    env_id = torch.cat(env_ids, dim=0)
    step = torch.cat(steps, dim=0)

    return X, Y, env_id, step


# ---------- 2. time-block split ----------
def split_by_step_blocks(X, Y, env_id, step, train_ratio=0.7, val_ratio=0.15):
    idx = torch.argsort(step)
    X = X[idx]
    Y = Y[idx]
    env_id = env_id[idx]
    step = step[idx]

    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = (X[:n_train], Y[:n_train], env_id[:n_train], step[:n_train])
    val = (
        X[n_train:n_train + n_val],
        Y[n_train:n_train + n_val],
        env_id[n_train:n_train + n_val],
        step[n_train:n_train + n_val],
    )
    test = (
        X[n_train + n_val:],
        Y[n_train + n_val:],
        env_id[n_train + n_val:],
        step[n_train + n_val:],
    )

    return train, val, test


# ---------- 3. normalization ----------
def compute_norm_stats(X_train):
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(dim=0)
    std = flat.std(dim=0).clamp_min(1e-6)
    return mean, std


def normalize_xy(X, Y, mean, std):
    Xn = (X - mean) / std
    Yn = (Y - mean) / std
    return Xn, Yn


def denormalize_xy(X, Y, mean, std):
    Xd = X * std + mean
    Yd = Y * std + mean
    return Xd, Yd


# ---------- 4. dataset ----------
class SeqDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# ---------- 5. model ----------
class ObstaclePredictorLSTM(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, num_layers=1, pred_len=3):
        super().__init__()
        self.pred_len = pred_len
        self.input_dim = input_dim

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, pred_len * input_dim),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last_h = out[:, -1, :]
        pred = self.head(last_h)
        pred = pred.view(-1, self.pred_len, self.input_dim)
        return pred


# ---------- 6. train / eval ----------
def run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_count = 0
    criterion = nn.MSELoss()

    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)

        pred = model(X)
        loss = criterion(pred, Y)

        if training:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        bs = X.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(total_count, 1)


# ---------- 7. plotting ----------
def plot_loss_curves(train_losses, val_losses, save_path):
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="training loss")
    plt.plot(epochs, val_losses, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training / Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_test_predictions(model, loader, device, mean, std):
    model.eval()
    preds_all = []
    targets_all = []
    inputs_all = []

    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            pred = model(X)
            preds_all.append(pred.cpu())
            targets_all.append(Y.cpu())
            inputs_all.append(X.cpu())

    preds = torch.cat(preds_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    inputs = torch.cat(inputs_all, dim=0)

    mean = mean.cpu()
    std = std.cpu()

    preds_denorm = preds * std + mean
    targets_denorm = targets * std + mean
    inputs_denorm = inputs * std + mean

    # 每个预测步的欧氏误差，shape: (N, pred_len)
    step_errors = torch.norm(preds_denorm - targets_denorm, dim=-1)
    step_error_mean = step_errors.mean(dim=0)
    step_error_std = step_errors.std(dim=0)

    return {
        "inputs_denorm": inputs_denorm,
        "preds_denorm": preds_denorm,
        "targets_denorm": targets_denorm,
        "step_errors": step_errors,
        "step_error_mean": step_error_mean,
        "step_error_std": step_error_std,
    }


def plot_test_error_by_horizon(step_error_mean, step_error_std, save_path):
    horizons = list(range(1, len(step_error_mean) + 1))
    y = step_error_mean.numpy()
    yerr = step_error_std.numpy()

    plt.figure(figsize=(8, 5))
    plt.plot(horizons, y, marker="o", label="mean error")
    plt.fill_between(
        horizons,
        y - yerr,
        y + yerr,
        alpha=0.2,
        label="±1 std",
    )
    plt.xlabel("Prediction horizon step")
    plt.ylabel("Euclidean position error")
    plt.title("Test Prediction Error by Horizon")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_test_example_trajectory(inputs_denorm, preds_denorm, targets_denorm, save_path, sample_index=None):
    n = preds_denorm.shape[0]
    if n == 0:
        return

    if sample_index is None:
        sample_index = random.randrange(n)

    history = inputs_denorm[sample_index]      # (5, 3)
    pred = preds_denorm[sample_index]          # (8, 3)
    target = targets_denorm[sample_index]      # (8, 3)

    t_hist = list(range(1, history.shape[0] + 1))
    t_future = list(range(history.shape[0] + 1, history.shape[0] + pred.shape[0] + 1))

    coord_names = ["x", "y", "z"]
    for dim, coord in enumerate(coord_names):
        plt.figure(figsize=(8, 5))
        plt.plot(t_hist, history[:, dim].numpy(), marker="o", label=f"history {coord}")
        plt.plot(t_future, target[:, dim].numpy(), marker="o", label=f"target {coord}")
        plt.plot(t_future, pred[:, dim].numpy(), marker="x", label=f"pred {coord}")
        plt.xlabel("Time step")
        plt.ylabel(coord)
        plt.title(f"Test Example Trajectory ({coord}-axis)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        root, ext = os.path.splitext(save_path)
        plt.savefig(f"{root}_{coord}{ext}", dpi=200)
        plt.close()


def main():
    data_dir = "/home/xwen/RL_UR5_IsaacLab/predictor_dataset_8_10"
    output_dir = "./predictor_train_outputs_8_10"
    os.makedirs(output_dir, exist_ok=True)

    X, Y, env_id, step = load_all_chunks(data_dir)
    print("all:", X.shape, Y.shape, env_id.shape, step.shape)

    train, val, test = split_by_step_blocks(X, Y, env_id, step)

    X_train, Y_train, _, _ = train
    X_val, Y_val, _, _ = val
    X_test, Y_test, _, _ = test

    mean, std = compute_norm_stats(X_train)

    X_train, Y_train = normalize_xy(X_train, Y_train, mean, std)
    X_val, Y_val = normalize_xy(X_val, Y_val, mean, std)
    X_test, Y_test = normalize_xy(X_test, Y_test, mean, std)

    train_ds = SeqDataset(X_train, Y_train)
    val_ds = SeqDataset(X_val, Y_val)
    test_ds = SeqDataset(X_test, Y_test)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ObstaclePredictorLSTM(input_dim=3, hidden_dim=64, num_layers=1, pred_len=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val = float("inf")
    save_path = os.path.join(output_dir, "best_predictor.pt")

    train_losses = []
    val_losses = []

    for epoch in range(1, 151):
        train_loss = run_epoch(model, train_loader, optimizer, device)
        val_loss = run_epoch(model, val_loader, None, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "best_val": best_val,
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                },
                save_path,
            )

    plot_loss_curves(
        train_losses,
        val_losses,
        os.path.join(output_dir, "loss_curve.png"),
    )

    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss = run_epoch(model, test_loader, None, device)
    print(f"best_val={best_val:.6f} test_loss={test_loss:.6f}")

    test_metrics = evaluate_test_predictions(
        model=model,
        loader=test_loader,
        device=device,
        mean=mean,
        std=std,
    )

    plot_test_error_by_horizon(
        test_metrics["step_error_mean"],
        test_metrics["step_error_std"],
        os.path.join(output_dir, "test_error_by_horizon.png"),
    )

    plot_test_example_trajectory(
        test_metrics["inputs_denorm"],
        test_metrics["preds_denorm"],
        test_metrics["targets_denorm"],
        os.path.join(output_dir, "test_example_trajectory.png"),
    )

    print("saved:")
    print(os.path.join(output_dir, "best_predictor.pt"))
    print(os.path.join(output_dir, "loss_curve.png"))
    print(os.path.join(output_dir, "test_error_by_horizon.png"))
    print(os.path.join(output_dir, "test_example_trajectory_x.png"))
    print(os.path.join(output_dir, "test_example_trajectory_y.png"))
    print(os.path.join(output_dir, "test_example_trajectory_z.png"))


if __name__ == "__main__":
    main()