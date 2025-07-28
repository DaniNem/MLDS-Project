from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union
from torchvision.datasets import Flowers102, VisionDataset
from torchvision.datasets.folder import default_loader
from sklearn.model_selection import train_test_split
import numpy as np


class MyFlowers102(Flowers102):
    def __init__(
            self,
            root: Union[str, Path],
            train: str = "train",
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            download: bool = False,
    ) -> None:

        VisionDataset.__init__(self,root, transform=transform, target_transform=target_transform)
        self._base_folder = Path(self.root) / "flowers-102"
        self._images_folder = self._base_folder / "jpg"

        if download:
            self.download()

        self.loader = default_loader

        if not self._check_integrity():
            raise RuntimeError("Dataset not found or corrupted. You can use download=True to download it")

        from scipy.io import loadmat

        set_ids = loadmat(self._base_folder / self._file_dict["setid"][0], squeeze_me=True)
        image_ids = np.concatenate([set_ids[split] for split in self._splits_map.values()]).tolist()

        labels = loadmat(self._base_folder / self._file_dict["label"][0], squeeze_me=True)
        image_id_to_label = dict(enumerate((labels["labels"] - 1).tolist(), 1))

        _labels = []
        _image_files = []
        for image_id in image_ids:
            _labels.append(image_id_to_label[image_id])
            _image_files.append(self._images_folder / f"image_{image_id:05d}.jpg")

        _image_files_train, _image_files_valid, _labels_train, _labels_valid = train_test_split(
            _image_files, _labels, test_size=0.1, random_state=42, shuffle=True
        )
        if train:
            self._labels = _labels_train
            self._image_files = _image_files_train

        else:
            self._labels = _labels_valid
            self._image_files = _image_files_valid
