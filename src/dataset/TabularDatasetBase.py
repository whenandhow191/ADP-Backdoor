from pathlib import Path
import pickle
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset


class TabularDatasetBase:
    """Shared dataset adapter for local tabular CSV/pickle datasets."""

    def __init__(
        self,
        *,
        dataset_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        cat_cols: list[str],
        num_cols: list[str],
        num_classes: int,
        args=None,
        test_size: float = 0.2,
        random_state: int | None = None,
        batch_size: int = 64,
        mapping_dir: str | Path | None = None,
    ):
        self.dataset_name = dataset_name
        self.num_classes = int(num_classes)
        self.test_size = test_size
        self.random_state = random_state
        self.batch_size = args.train_batch_size if args else batch_size
        self.num_workers = args.num_workers if args else 0
        self.mapping_dir = Path(mapping_dir or Path("mappings") / dataset_name)
        self.largest_p = 5

        X = X.copy().reset_index(drop=True)
        self.cat_cols = [col for col in cat_cols if col in X.columns]
        self.num_cols = [col for col in num_cols if col in X.columns and col not in self.cat_cols]
        self.feature_names = X.columns.tolist()
        self.column_idx = {col: idx for idx, col in enumerate(self.feature_names)}
        self.cat_cols_idx = [self.column_idx[col] for col in self.cat_cols]
        self.num_cols_idx = [self.column_idx[col] for col in self.num_cols]

        self.X_original = X.copy()
        self.y = pd.Series(y).reset_index(drop=True).astype("int64")
        self.X_encoded = X.copy()

        if self.cat_cols:
            cat_frame = self.X_encoded[self.cat_cols].astype("object").where(
                self.X_encoded[self.cat_cols].notna(),
                "MISSING_VALUE",
            )
            cat_frame = cat_frame.astype(str)
            self.ordinal_encoder = OrdinalEncoder(dtype=np.float64)
            self.X_encoded[self.cat_cols] = self.ordinal_encoder.fit_transform(cat_frame)
            self.FTT_n_categories = tuple(int(self.X_encoded[col].nunique()) for col in self.cat_cols)
        else:
            self.ordinal_encoder = None
            self.FTT_n_categories = ()

        for col in self.num_cols:
            self.X_encoded[col] = pd.to_numeric(self.X_encoded[col], errors="coerce")
        if self.num_cols:
            self.X_encoded[self.num_cols] = self.X_encoded[self.num_cols].replace([np.inf, -np.inf], np.nan)
            self.X_encoded[self.num_cols] = self.X_encoded[self.num_cols].fillna(0.0)
            self.std_scaler = StandardScaler()
            self.X_encoded[self.num_cols] = self.std_scaler.fit_transform(self.X_encoded[self.num_cols])
        else:
            self.std_scaler = None

        self.primary_mappings = {col: {} for col in self.cat_cols}
        self.delta_r_values = {col: 0.0 for col in self.cat_cols}
        self.hierarchical_mappings = {col: {} for col in self.cat_cols}
        self.lookup_tables = {col: {} for col in self.cat_cols}
        self.converted_X_encoded = None

    def _split(self, X_frame: pd.DataFrame, test_size=None, random_state=None):
        if test_size is None:
            test_size = self.test_size
        if random_state is None:
            random_state = self.random_state
        counts = self.y.value_counts()
        stratify = self.y if len(counts) > 1 and int(counts.min()) >= 2 else None
        return train_test_split(
            X_frame,
            self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

    def _make_loaders(self, train_dataset, test_dataset, batch_size):
        pin_memory = torch.cuda.is_available()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            persistent_workers=self.num_workers > 0,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            persistent_workers=self.num_workers > 0,
        )
        return train_loader, test_loader

    def get_normal_datasets(self, dataloader=False, batch_size=None, test_size=None, random_state=None):
        if batch_size is None:
            batch_size = self.batch_size
        X_train, X_test, y_train, y_test = self._split(self.X_encoded, test_size, random_state)

        train_dataset = TensorDataset(
            torch.tensor(X_train.values, dtype=torch.float32),
            torch.tensor(y_train.values, dtype=torch.long),
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test.values, dtype=torch.float32),
            torch.tensor(y_test.values, dtype=torch.long),
        )
        if dataloader:
            return self._make_loaders(train_dataset, test_dataset, batch_size)
        return train_dataset, test_dataset

    def get_normal_datasets_FTT(self, dataloader=False, batch_size=None, test_size=None, random_state=None):
        if batch_size is None:
            batch_size = self.batch_size
        X_cat = self.X_encoded[self.cat_cols] if self.cat_cols else pd.DataFrame(index=self.X_encoded.index)
        X_num = self.X_encoded[self.num_cols] if self.num_cols else pd.DataFrame(index=self.X_encoded.index)
        counts = self.y.value_counts()
        stratify = self.y if len(counts) > 1 and int(counts.min()) >= 2 else None
        X_train_cat, X_test_cat, X_train_num, X_test_num, y_train, y_test = train_test_split(
            X_cat,
            X_num,
            self.y,
            test_size=self.test_size if test_size is None else test_size,
            random_state=self.random_state if random_state is None else random_state,
            stratify=stratify,
        )
        train_dataset = TensorDataset(
            torch.tensor(X_train_cat.values, dtype=torch.long),
            torch.tensor(X_train_num.values, dtype=torch.float32),
            torch.tensor(y_train.values, dtype=torch.long),
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test_cat.values, dtype=torch.long),
            torch.tensor(X_test_num.values, dtype=torch.float32),
            torch.tensor(y_test.values, dtype=torch.long),
        )
        if dataloader:
            return self._make_loaders(train_dataset, test_dataset, batch_size)
        return train_dataset, test_dataset

    def get_normal_datasets_ohe(self, dataloader=False, batch_size=None, test_size=None, random_state=None):
        if not self.cat_cols:
            return self.get_normal_datasets(dataloader, batch_size, test_size, random_state)
        if batch_size is None:
            batch_size = self.batch_size
        try:
            onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        except TypeError:
            onehot_encoder = OneHotEncoder(sparse=False, handle_unknown="ignore")
        X_ohe = onehot_encoder.fit_transform(self.X_encoded[self.cat_cols])
        ohe_columns = onehot_encoder.get_feature_names_out(self.cat_cols)
        X_ohe_df = pd.DataFrame(X_ohe, columns=ohe_columns, index=self.X_encoded.index)
        X_encoded_ohe = pd.concat([X_ohe_df, self.X_encoded[self.num_cols]], axis=1)
        X_train, X_test, y_train, y_test = self._split(X_encoded_ohe, test_size, random_state)
        train_dataset = TensorDataset(
            torch.tensor(X_train.values, dtype=torch.float32),
            torch.tensor(y_train.values, dtype=torch.long),
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test.values, dtype=torch.float32),
            torch.tensor(y_test.values, dtype=torch.long),
        )
        if dataloader:
            return self._make_loaders(train_dataset, test_dataset, batch_size)
        return train_dataset, test_dataset

    def compute_primary_frequency_mapping(self):
        for col in self.cat_cols:
            freq_counts = self.X_encoded[col].value_counts().sort_index()
            if freq_counts.empty:
                self.primary_mappings[col] = {}
                continue
            c_max = float(freq_counts.max())
            if c_max <= 1.0:
                self.primary_mappings[col] = {category: 1.0 for category in freq_counts.index}
                continue
            self.primary_mappings[col] = {
                category: round((c_max - float(count)) / (c_max - 1.0), 5)
                for category, count in freq_counts.items()
            }

    def compute_adaptive_delta_r(self):
        self.largest_p = 5
        for col in self.cat_cols:
            values = sorted(set(self.primary_mappings[col].values()))
            if len(values) < 2:
                self.delta_r_values[col] = 0.0
                continue
            diffs = [b - a for a, b in zip(values, values[1:]) if b > a]
            if not diffs:
                self.delta_r_values[col] = 0.0
                continue
            delta_r_min = min(diffs)
            decimal_part = f"{delta_r_min:.10f}".split(".")[1]
            p = 0
            for idx, digit in enumerate(decimal_part, start=1):
                if digit != "0":
                    p = idx
                    break
            self.largest_p = max(self.largest_p, p)
            self.delta_r_values[col] = 10 ** (-(p + 1))

    def compute_hierarchical_mapping(self):
        precision = max(6, self.largest_p + 1)
        for col in self.cat_cols:
            primary_mapping = self.primary_mappings[col]
            delta_r = self.delta_r_values[col]
            inverted = {}
            for category, r_value in primary_mapping.items():
                inverted.setdefault(r_value, []).append(category)

            hierarchical = {}
            lookup = {}
            fallback_delta = 10 ** (-precision)
            if delta_r <= 0 and len(primary_mapping) > 1:
                fallback_delta = 1.0

            for r_value, categories in sorted(inverted.items(), key=lambda item: item[0]):
                for offset, category in enumerate(sorted(categories)):
                    step = delta_r if delta_r > 0 else fallback_delta
                    r_prime = round(float(r_value) + offset * step, precision)
                    while r_prime in lookup and lookup[r_prime] != category:
                        r_prime = round(r_prime + max(step, 10 ** (-precision)), precision)
                    hierarchical[category] = r_prime
                    lookup[r_prime] = category

            self.hierarchical_mappings[col] = hierarchical
            self.lookup_tables[col] = lookup

    def get_primary_mappings(self):
        return self.primary_mappings

    def get_adaptive_delta_r(self):
        return self.delta_r_values

    def get_hierarchical_mappings(self):
        return self.hierarchical_mappings

    def get_lookup_tables(self):
        return self.lookup_tables

    def Conv(self):
        self.converted_X_encoded = self.X_encoded.copy()
        if not self.cat_cols:
            return self.converted_X_encoded

        self.compute_primary_frequency_mapping()
        self.compute_adaptive_delta_r()
        self.compute_hierarchical_mapping()
        for col in self.cat_cols:
            self.converted_X_encoded[col] = self.converted_X_encoded[col].map(self.hierarchical_mappings[col])
        self.save_mappings()
        return self.converted_X_encoded

    def get_converted_dataset(self, dataloader=False, test_size=None, random_state=None, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        converted = self.Conv()
        X_train, X_test, y_train, y_test = self._split(converted, test_size, random_state)
        train_dataset = TensorDataset(
            torch.tensor(X_train.values, dtype=torch.float32),
            torch.tensor(y_train.values, dtype=torch.long),
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test.values, dtype=torch.float32),
            torch.tensor(y_test.values, dtype=torch.long),
        )
        if dataloader:
            return self._make_loaders(train_dataset, test_dataset, batch_size)
        return train_dataset, test_dataset

    def save_mappings(self, directory=None):
        path = Path(directory) if directory is not None else self.mapping_dir
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "hierarchical_mappings.pkl", "wb") as f:
            pickle.dump(self.hierarchical_mappings, f)
        with open(path / "lookup_tables.pkl", "wb") as f:
            pickle.dump(self.lookup_tables, f)

    def load_mappings(self, directory=None):
        path = Path(directory) if directory is not None else self.mapping_dir
        hierarchical_mappings_path = path / "hierarchical_mappings.pkl"
        lookup_tables_path = path / "lookup_tables.pkl"
        if not hierarchical_mappings_path.exists() or not lookup_tables_path.exists():
            raise FileNotFoundError(f"Mapping files not found in directory '{path.resolve()}'.")
        with open(hierarchical_mappings_path, "rb") as f:
            self.hierarchical_mappings = pickle.load(f)
        with open(lookup_tables_path, "rb") as f:
            self.lookup_tables = pickle.load(f)

    def _get_dataset_data(self, dataset) -> Tuple[np.ndarray, np.ndarray]:
        if len(dataset.tensors) == 2:
            X_tensor, y_tensor = dataset.tensors
            return X_tensor.detach().cpu().numpy(), y_tensor.detach().cpu().numpy()
        if len(dataset.tensors) == 3:
            x_cat, x_num, y_tensor = dataset.tensors
            X = np.zeros((len(y_tensor), len(self.feature_names)), dtype=np.float32)
            if self.cat_cols_idx:
                X[:, self.cat_cols_idx] = x_cat.detach().cpu().numpy()
            if self.num_cols_idx:
                X[:, self.num_cols_idx] = x_num.detach().cpu().numpy()
            return X, y_tensor.detach().cpu().numpy()
        raise ValueError(f"Unsupported TensorDataset with {len(dataset.tensors)} tensors.")

    def round_rjl(self, X: torch.Tensor) -> torch.Tensor:
        if not isinstance(X, torch.Tensor):
            raise TypeError("Input X must be a torch.Tensor.")
        if self.cat_cols and not any(self.lookup_tables[col] for col in self.cat_cols):
            self.Conv()
        X_rounded = X.clone().detach().cpu().numpy()
        for col in self.cat_cols:
            col_idx = self.column_idx[col]
            rjl_values = np.array(sorted(self.lookup_tables[col].keys()), dtype=np.float64)
            if rjl_values.size == 0:
                continue
            feature_values = X_rounded[:, col_idx]
            closest_indices = np.abs(feature_values[:, np.newaxis] - rjl_values[np.newaxis, :]).argmin(axis=1)
            X_rounded[:, col_idx] = rjl_values[closest_indices]
        return torch.tensor(X_rounded, dtype=torch.float32)

    def Revert(self, converted_dataset: TensorDataset, FTT=False) -> TensorDataset:
        if len(converted_dataset.tensors) != 2:
            raise ValueError("Revert expects a TensorDataset with feature and label tensors.")
        X_tensor, y_tensor = converted_dataset.tensors
        X_np = X_tensor.detach().cpu().numpy().copy()
        if self.cat_cols and not any(self.lookup_tables[col] for col in self.cat_cols):
            self.Conv()
        for col in self.cat_cols:
            col_idx = self.column_idx[col]
            lookup = self.lookup_tables[col]
            keys = np.array(sorted(lookup.keys()), dtype=np.float64)
            if keys.size == 0:
                continue
            values = X_np[:, col_idx]
            closest_indices = np.abs(values[:, np.newaxis] - keys[np.newaxis, :]).argmin(axis=1)
            X_np[:, col_idx] = [lookup[float(keys[idx])] for idx in closest_indices]

        X_reverted_tensor = torch.tensor(X_np, dtype=torch.float32)
        if FTT:
            X_categorical = X_reverted_tensor[:, self.cat_cols_idx].to(torch.long)
            X_numerical = X_reverted_tensor[:, self.num_cols_idx]
            return TensorDataset(X_categorical, X_numerical, y_tensor.detach().cpu().long())
        return TensorDataset(X_reverted_tensor, y_tensor.detach().cpu().long())
