import torch
import torchvision.models as models
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


model = models.vgg16(pretrained=False)

model.load_state_dict(torch.load("vgg16-397923af.pth"))
for param in model.parameters():
    param.requires_grad = False
model.eval()


transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder("dataset/train", transform=transform)
val_data = datasets.ImageFolder("dataset/val", transform=transform)


train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)

image = Image.open("imgs/ostrich.png")

input_tensor = transform(image)
input_batch = input_tensor.unsqueeze(0)

with torch.no_grad():
    output = model(input_batch)


probabilities = torch.nn.functional.softmax(output[0], dim=0)

top_prob, top_class = torch.topk(probabilities, 1)

with open("imagenet_classes.txt") as f:
    labels = [line.strip() for line in f.readlines()]

predicted_label = labels[top_class.item()]

print("item: ", top_class.item())
print("Prediction:", predicted_label)
print("Confidence:", top_prob.item())