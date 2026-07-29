import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.callbacks import Callback
import time


def _format_metric(value, digits=4):
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _first_metric(logs, *names):
    for name in names:
        if name in logs:
            return logs.get(name)
    return None


class TabNetEpochLogger(Callback):
    def __init__(self, max_epochs: int):
        super().__init__()
        self.max_epochs = max_epochs
        self.fit_start = None
        self.epoch_start = None
        self.batch_start = None
        self.train_time = 0.0

    def on_train_begin(self, logs=None):
        self.fit_start = time.perf_counter()
        print("Training begins now.", flush=True)

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.perf_counter()
        self.train_time = 0.0

    def on_batch_begin(self, batch, logs=None):
        self.batch_start = time.perf_counter()

    def on_batch_end(self, batch, logs=None):
        if self.batch_start is not None:
            self.train_time += time.perf_counter() - self.batch_start

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        now = time.perf_counter()
        epoch_time = now - self.epoch_start if self.epoch_start is not None else 0.0
        total_time = now - self.fit_start if self.fit_start is not None else epoch_time
        val_time = max(0.0, epoch_time - self.train_time)
        train_metric = _first_metric(logs, "train_accuracy", "train_auc", "train_balanced_accuracy")
        valid_metric = _first_metric(logs, "valid_accuracy", "valid_auc", "valid_balanced_accuracy")
        train_metric_name = (
            "Acc" if "train_accuracy" in logs else "AUC" if "train_auc" in logs else "Metric"
        )
        valid_metric_name = (
            "Acc" if "valid_accuracy" in logs else "AUC" if "valid_auc" in logs else "Metric"
        )
        print(
            f"Epoch {epoch + 1}/{self.max_epochs} | "
            f"Train Loss: {_format_metric(logs.get('loss'))} | "
            f"Train {train_metric_name}: {_format_metric(train_metric)} | "
            f"Val {valid_metric_name}: {_format_metric(valid_metric)} | "
            f"Train Time: {self.train_time:.1f}s | Val Time: {val_time:.1f}s | "
            f"Epoch Time: {epoch_time:.1f}s | Total Time: {total_time:.1f}s",
            flush=True,
        )


class TabNetModel:
    def __init__(self, n_d=64, n_a=64, n_steps=5, gamma=1.5, n_independent=2, n_shared=2, momentum=0.3, mask_type='entmax', args=None):
        """
        Initializes a TabNet classifier model with customizable hyperparameters.
        
        Parameters:
        n_d (int): Dimension of the decision prediction layer.
        n_a (int): Dimension of the attention embedding.
        n_steps (int): Number of steps in the architecture.
        gamma (float): Relaxation parameter for TabNet architecture.
        n_independent (int): Number of independent Gated Linear Units layers.
        n_shared (int): Number of shared Gated Linear Units layers.
        momentum (float): Momentum for the batch normalization.
        

        """
        self.model_name = "TabNet"
        self.n_d = getattr(args, "tabnet_n_d", n_d) if args else n_d
        self.n_a = getattr(args, "tabnet_n_a", n_a) if args else n_a
        self.n_steps = getattr(args, "tabnet_n_steps", n_steps) if args else n_steps
        self.gamma = gamma
        self.n_independent = n_independent
        self.n_shared = n_shared
        self.momentum = momentum
        self.mask_type = mask_type
        self.num_workers = args.num_workers if args else 0
        self.batch_size = args.train_batch_size if args else 1024
        self.virtual_batch_size = getattr(args, "tabnet_virtual_batch_size", 128) if args else 128
        self.patience = getattr(args, "tabnet_patience", 15) if args else 15
        self.quiet_reports = bool(getattr(args, "quiet_reports", False)) if args else False
        self.verbose = 0

        self.max_epochs = 65
        if args and args.dataset_name.lower() == "higgs":
            self.max_epochs = 65
        requested_epochs = getattr(args, "tabnet_epochs", None) if args else None
        if requested_epochs is not None:
            self.max_epochs = requested_epochs



        # Initialize the TabNet model
        self.model = TabNetClassifier(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            n_independent=self.n_independent,
            n_shared=self.n_shared,
            momentum=self.momentum,
            mask_type=self.mask_type,
            device_name="cuda" if torch.cuda.is_available() else "cpu",
            verbose=self.verbose,

        )


    def to(self, device: torch.device):
        """
        Moves the model to the specified device.

        Parameters:
        device (torch.device): The device to move the model to.
        """
        self.model.device = device  # Set the device for the TabNet model

    

    def get_model(self):
        """
        Returns the initialized TabNet model for use in training or evaluation.
        
        Returns:
        model (TabNetClassifier): The TabNet classifier instance.
        """
        return self.model

    def fit(
        self,
        X_train,
        y_train,
        X_valid=None,
        y_valid=None,
        max_epochs=None,
        patience=None,
        batch_size=None,
        virtual_batch_size=None,
        callbacks=None,
    ):
        """
        Trains the TabNet model using the provided training data.
        
        Parameters:
        X_train (array-like): Input features for training.
        y_train (array-like): Labels for training.
        X_valid (array-like): Input features for validation (optional).
        y_valid (array-like): Labels for validation (optional).
        max_epochs (int): Maximum number of epochs for training.
        patience (int): Number of epochs with no improvement before stopping training early.
        batch_size (int): Batch size for training.
        virtual_batch_size (int): Size of virtual batches for memory-efficient training.
        
        Returns:
        None
        """

        if max_epochs is None:
            max_epochs = self.max_epochs
        if patience is None:
            patience = self.patience
        
        if batch_size is None:
            batch_size = self.batch_size
        if virtual_batch_size is None:
            virtual_batch_size = self.virtual_batch_size
        virtual_batch_size = min(virtual_batch_size, batch_size)
        
        pin_memory = torch.cuda.is_available()
        callback_list = list(callbacks or [])
        if not self.quiet_reports:
            callback_list.append(TabNetEpochLogger(max_epochs=max_epochs))

        # Train the model
        self.model.fit(
            X_train=X_train, y_train=y_train,
            eval_set=[(X_train, y_train), (X_valid, y_valid)] if X_valid is not None and y_valid is not None else None,
            eval_name=["train", "valid"] if X_valid is not None and y_valid is not None else None,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            callbacks=callback_list or None,
        )
    
    def predict(self, X_test):
        """
        Makes predictions on the provided test data using the trained TabNet model.
        
        Parameters:
        X_test (array-like): Input features for testing.
        
        Returns:
        preds (array-like): Predicted labels for the test data.
        """
        return self.model.predict(X_test)
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # Return logits for the input features
        # Convert numpy array to PyTorch tensor
        proba = self.model.predict_proba(X)
        return torch.tensor(proba)
    

    def forward_embeddings(self, X: torch.Tensor) -> torch.Tensor:
        """
        Returns the penultimate-layer embeddings from TabNet, i.e., the final
        representation produced by self.model.network(...) before the classification head.

        This can be used to perform tasks like Spectral Signature defense, where we need
        hidden representations rather than final predictions.

        Parameters:
        X (torch.Tensor): Input tensor of shape [batch_size, n_features].

        Returns:
        torch.Tensor: Penultimate-layer representation of shape [batch_size, n_d].
        """
        # According to the PyTorch TabNet library, calling `self.model.network(...)`
        # yields (output, M_loss) where 'output' is a [batch_size, n_d] representation
        # (pre-classification), and M_loss is a mask loss not relevant here.

        device = X.device
        self.model.network.eval()
        with torch.no_grad():
            # Convert input to float if needed
            # X_float = X.float()
            output, _ = self.model.network(X)
            # 'output' should be [batch_size, n_d], the final TabNet representation
        return output.to(device)
    

    def save_model(self, filepath):
        """
        Saves the trained TabNet model to the specified file path.
        
        Parameters:
        filepath (str): File path to save the model.
        
        Returns:
        None
        """
        self.model.save_model(filepath)
    
    def load_model(self, filepath):
        """
        Loads a pre-trained TabNet model from the specified file path.
        
        Parameters:
        filepath (str): File path to load the model from.
        
        Returns:
        None
        """
        self.model.load_model(filepath)

    
    def eval(self):
        self.model.network.eval()



# Example usage:
# Initialize a TabNet model
# tabnet_model = TabNetModel(input_dim=54, output_dim=7)
# Train the model
# tabnet_model.fit(X_train, y_train, X_valid=X_val, y_valid=y_val)
# Get the trained model
# model = tabnet_model.get_model()
