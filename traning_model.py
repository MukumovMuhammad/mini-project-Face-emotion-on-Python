import torch
import torchvision.models as models
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as transforms
import torchvision.io as tv_io
from torch import utils
import glob
from PIL import Image
from torchvision.models import VGG16_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#Preparing transform
DATA_LABELS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"] 

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

#Loading datasets and model


weights = VGG16_Weights.DEFAULT
pre_trans = weights.transforms()

#Loadign models

model = models.vgg16(pretrained=False)

model.load_state_dict(torch.load("vgg16-397923af.pth"))


for param in model.parameters():
    param.requires_grad = False

# Change classifier
DATA_LABELS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
num_classes = len(DATA_LABELS)  # 5
model.classifier[6] = nn.Linear(4096, num_classes)

    
class MyDataset(Dataset):
    def __init__(self, data_dir, labels, transform):
        self.transform = transform
        self.samples = []
        for l_idx, label in enumerate(labels):
            for path in glob.glob(f"{data_dir}{label}/*.*"):
                self.samples.append((path, l_idx))
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.samples)


n = 16


train_data = MyDataset("dataset/train/", DATA_LABELS, transform)
valid_data = MyDataset("dataset/val/", DATA_LABELS, transform)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=16, shuffle=False)







##### Training!!!
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters())


def trainAndValid(epoches):
   for epoch in range(10):
    model.train()
    running_loss = 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")




print("#######Starting the training!#######")
trainAndValid(10)





