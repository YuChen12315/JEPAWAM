import csv
import os


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _scipy_signal():
    import scipy.signal as signal

    return signal

def restore_best(checkpoint, loss_history=None, metric_key="loss_action", default=float("inf")):
    """Restore ``(best_value, best_epoch)`` for a resumed run.

    Prefers the value stored in the checkpoint. Older checkpoints fall back to
    the validation column in ``metrics.csv``.
    """
    if isinstance(checkpoint, dict) and "best_val" in checkpoint and checkpoint["best_val"] is not None:
        return float(checkpoint["best_val"]), int(checkpoint.get("best_epoch") or 0)
    if loss_history is not None:
        found = loss_history.best(metric_key, split="val")
        if found is not None:
            return found
    return float(default), 0


class LossHistory:
    METRIC_KEYS = (
        "loss",
        "loss_action",
        "loss_fm",
        "loss_ae",
        "loss_ic",
        "loss_jepa",
        "loss_residual",
        "loss_latent",
        "loss_ref",
        "loss_pred",
        "mae",
    )
    METRIC_TITLES = {
        "loss": "Total Loss",
        "loss_action": "Action Loss (SmoothL1)",
        "loss_fm": "Action Flow-Matching Loss",
        "loss_ae": "Action AE Loss",
        "loss_ic": "Inference Consistency Loss",
        "loss_jepa": "JEPA Alignment Loss (1 - cos)",
        "loss_residual": "Residual Loss (delta^2)",
        "loss_latent": "Latent Loss (MSE)",
        "loss_ref": "Refinement Loss (MSE, v-pred)",
        "loss_pred": "Tactile Prediction Loss (SmoothL1)",
        "mae": "Action MAE",
    }

    def __init__(self, log_dir, val_loss_flag=False, plot_interval=5):
        self.log_dir = log_dir
        self.val_loss_flag = val_loss_flag
        self.plot_interval = max(1, int(plot_interval))
        self.epoch_count = 0
        self.train_history = {k: [] for k in self.METRIC_KEYS}
        self.val_history = {k: [] for k in self.METRIC_KEYS} if val_loss_flag else None
        self._train_epochs = {k: [] for k in self.METRIC_KEYS}
        self._val_epochs = {k: [] for k in self.METRIC_KEYS} if val_loss_flag else None
        os.makedirs(self.log_dir, exist_ok=True)
        self._metrics_log_path = os.path.join(self.log_dir, "metrics.csv")
        if not os.path.exists(self._metrics_log_path):
            self._write_header()
        else:
            self._load_metrics()

    def _write_header(self):
        header = "epoch," + ",".join(f"train_{k}" for k in self.METRIC_KEYS)
        if self.val_loss_flag:
            header += "," + ",".join(f"val_{k}" for k in self.METRIC_KEYS)
        with open(self._metrics_log_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")

    @staticmethod
    def _parse_cell(value):
        if value is None:
            return None
        value = str(value).strip()
        if not value:
            return None
        return float(value)

    def _load_metrics(self):
        with open(self._metrics_log_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "epoch" not in reader.fieldnames:
                return
            max_epoch = 0
            n_rows = 0
            for row in reader:
                n_rows += 1
                epoch_cell = self._parse_cell(row.get("epoch"))
                epoch = int(epoch_cell) if epoch_cell is not None else n_rows
                max_epoch = max(max_epoch, epoch)
                for key in self.METRIC_KEYS:
                    train_value = self._parse_cell(row.get(f"train_{key}"))
                    if train_value is not None:
                        self.train_history[key].append(train_value)
                        self._train_epochs[key].append(epoch)
                    if self.val_loss_flag:
                        val_value = self._parse_cell(row.get(f"val_{key}"))
                        if val_value is not None:
                            self.val_history[key].append(val_value)
                            self._val_epochs[key].append(epoch)
            self.epoch_count = max_epoch
        if self.epoch_count:
            print(f"loaded {self.epoch_count} loss records from {self._metrics_log_path}")

    def best(self, key, split="val"):
        """Return ``(value, epoch)`` for the smallest logged ``key``, or None."""
        if split == "val":
            values, epochs = self.val_history, self._val_epochs
        else:
            values, epochs = self.train_history, self._train_epochs
        if not values or not values.get(key):
            return None
        index = min(range(len(values[key])), key=lambda i: values[key][i])
        return float(values[key][index]), int(epochs[key][index])

    @staticmethod
    def _normalize_metrics(metrics):
        if isinstance(metrics, (int, float)):
            return {"loss": float(metrics)}
        return {k: float(metrics[k]) for k in LossHistory.METRIC_KEYS if k in metrics}

    def append_loss(self, train_metrics, val_metrics=None):
        train = self._normalize_metrics(train_metrics)
        val = None
        if self.val_loss_flag and val_metrics is not None:
            val = self._normalize_metrics(val_metrics)

        self.epoch_count += 1
        for key in self.METRIC_KEYS:
            if key in train:
                self.train_history[key].append(train[key])
                self._train_epochs[key].append(self.epoch_count)
            if val is not None and key in val:
                self.val_history[key].append(val[key])
                self._val_epochs[key].append(self.epoch_count)
        self._write_metrics_row(train, val)

        if self.epoch_count % self.plot_interval == 0:
            self.plot_metrics()

    def finalize(self):
        if self.epoch_count > 0 and self.epoch_count % self.plot_interval != 0:
            self.plot_metrics()

    def _write_metrics_row(self, train, val):
        row = [str(self.epoch_count)]
        row.extend(f"{train.get(k, ''):.8f}" if k in train else "" for k in self.METRIC_KEYS)
        if self.val_loss_flag:
            if val is not None:
                row.extend(f"{val.get(k, ''):.8f}" if k in val else "" for k in self.METRIC_KEYS)
            else:
                row.extend([""] * len(self.METRIC_KEYS))
        with open(self._metrics_log_path, "a", encoding="utf-8") as f:
            f.write(",".join(row) + "\n")

    @staticmethod
    def _smooth_curve(values):
        if len(values) < 5:
            return None
        window = 5 if len(values) < 25 else 15
        if window % 2 == 0:
            window -= 1
        window = min(window, len(values) if len(values) % 2 == 1 else len(values) - 1)
        if window < 3:
            return None
        try:
            return _scipy_signal().savgol_filter(values, window, min(3, window))
        except Exception:
            return None

    def _has_metric(self, key):
        if self.train_history[key]:
            return True
        return bool(self.val_loss_flag and self.val_history and self.val_history[key])

    def _active_keys(self):
        return [k for k in self.METRIC_KEYS if self._has_metric(k)]

    def _plot_metric_axis(self, ax, key, train_color, val_color):
        plotted = False
        train_vals = self.train_history[key]
        if train_vals:
            iters = range(len(train_vals))
            ax.plot(iters, train_vals, color=train_color, linewidth=1.5, label="train")
            smooth_train = self._smooth_curve(train_vals)
            if smooth_train is not None:
                ax.plot(iters, smooth_train, color="green", linestyle="--", linewidth=1.5, label="smooth train")
            plotted = True
        if self.val_loss_flag and self.val_history[key]:
            val_vals = self.val_history[key]
            val_iters = range(len(val_vals))
            ax.plot(val_iters, val_vals, color=val_color, linewidth=1.5, label="val")
            smooth_val = self._smooth_curve(val_vals)
            if smooth_val is not None:
                ax.plot(val_iters, smooth_val, color="purple", linestyle="--", linewidth=1.5, label="smooth val")
            plotted = True
        if not plotted:
            return
        ax.set_title(self.METRIC_TITLES[key])
        ax.set_xlabel("Record #")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    @staticmethod
    def _subplot_layout(n):
        if n <= 1:
            return 1, 1, (8, 5)
        if n == 2:
            return 1, 2, (12, 4.5)
        if n == 3:
            return 1, 3, (15, 4.5)
        if n == 4:
            return 2, 2, (12, 8)
        ncols = 3
        nrows = (n + ncols - 1) // ncols
        return nrows, ncols, (15, 4.5 * nrows)

    def plot_metrics(self):
        keys = self._active_keys()
        if not keys:
            return

        plt = _plt()
        n = len(keys)
        nrows, ncols, figsize = self._subplot_layout(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes_flat = [axes] if n == 1 else list(axes.flatten())
        palette = (
            ("red", "blue"),
            ("darkorange", "deepskyblue"),
            ("saddlebrown", "navy"),
            ("crimson", "steelblue"),
            ("mediumvioletred", "teal"),
            ("olive", "cadetblue"),
            ("tomato", "slateblue"),
            ("darkgoldenrod", "royalblue"),
        )
        for i, (ax, key) in enumerate(zip(axes_flat, keys)):
            tc, vc = palette[i % len(palette)]
            self._plot_metric_axis(ax, key, tc, vc)
        for ax in axes_flat[n:]:
            ax.set_visible(False)
        fig.suptitle("Training Metrics", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(self.log_dir, "loss_overview.png"), dpi=100)
        plt.close(fig)

        self._plot_metric_axis_only("loss", os.path.join(self.log_dir, "train_loss.png"), "train")
        if self._has_metric("loss_jepa"):
            self._plot_metric_axis_only(
                "loss_jepa", os.path.join(self.log_dir, "train_loss_jepa.png"), "train"
            )
        if self.val_loss_flag:
            self._plot_metric_axis_only("loss", os.path.join(self.log_dir, "val_loss.png"), "val")
            if self._has_metric("loss_jepa"):
                self._plot_metric_axis_only(
                    "loss_jepa", os.path.join(self.log_dir, "val_loss_jepa.png"), "val"
                )

    def _plot_metric_axis_only(self, key, save_path, mode):
        plt = _plt()
        if mode == "train":
            if not self.train_history[key]:
                return
            fig, ax = plt.subplots(figsize=(8, 5))
            self._plot_metric_axis(ax, key, "red", "blue")
            ax.set_ylabel("Train Loss")
        else:
            if not self.val_history or not self.val_history[key]:
                return
            fig, ax = plt.subplots(figsize=(8, 5))
            val_vals = self.val_history[key]
            val_iters = range(len(val_vals))
            ax.plot(val_iters, val_vals, color="blue", linewidth=2, label="val")
            smooth_val = self._smooth_curve(val_vals)
            if smooth_val is not None:
                ax.plot(val_iters, smooth_val, color="purple", linestyle="--", linewidth=2, label="smooth val")
            ax.set_title(self.METRIC_TITLES[key])
            ax.set_xlabel("Record #")
            ax.set_ylabel("Val Loss")
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(save_path, dpi=100)
        plt.close(fig)