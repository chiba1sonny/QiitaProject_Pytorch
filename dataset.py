"""A single class folder as a PyTorch Dataset."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class mydata(Dataset):
    def __init__(self, root_dir, label_dir, transform=None):
        self.label_dir = label_dir
        self.transform = transform
        self.path = Path(root_dir) / label_dir
        self.img_path = sorted(
            p for p in self.path.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

    def __getitem__(self, idx):
        with Image.open(self.img_path[idx]) as file:
            image = file.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.label_dir

    def __len__(self):
        return len(self.img_path)
