import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns
import os


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


data_dir = "data"
augmented_dir = "augmented"
os.makedirs(augmented_dir, exist_ok=True)
model_path = "plant_disease_resnet18_customfc_noseed.pth"


train_transform = transforms.Compose([
   transforms.Resize((224, 224)),
   transforms.RandomHorizontalFlip(),
   transforms.RandomRotation(20),
   transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
   transforms.ToTensor(),
   transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])


test_transform = transforms.Compose([
   transforms.Resize((224, 224)),
   transforms.ToTensor(),
   transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])


full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
class_names = full_dataset.classes
print(f"Total classes: {len(class_names)} | Sample classes: {class_names[:5]}")


train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
train_dataset.dataset.transform = train_transform
test_dataset.dataset.transform = test_transform


train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)


for i in range(min(5, len(train_dataset))):
   img, label = train_dataset[i]
   mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
   std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
   img_denorm = torch.clamp(img * std + mean, 0, 1)
   save_path = os.path.join(augmented_dir, f"sample_{i}_{class_names[label]}.png")
   plt.imsave(save_path, img_denorm.permute(1,2,0).numpy())
print(f"✅ 5 augmented samples saved in {augmented_dir}")


model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features


model.fc = nn.Sequential(
   nn.Linear(num_ftrs, 512),
   nn.ReLU(),
   nn.Dropout(0.4),
   nn.Linear(512, 256),
   nn.ReLU(),
   nn.Dropout(0.3),
   nn.Linear(256, len(class_names))
)
model = model.to(device)


for param in model.parameters():
   param.requires_grad = False


for name, param in model.named_parameters():
   if name.startswith("layer2") or name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc"):
       param.requires_grad = True


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)


epochs = 5
train_losses = []


for epoch in range(epochs):
   model.train()
   running_loss, all_preds, all_labels = 0, [], []


   for images, labels in train_loader:
       images, labels = images.to(device), labels.to(device)
       optimizer.zero_grad()
       outputs = model(images)
       loss = criterion(outputs, labels)
       loss.backward()
       optimizer.step()


       running_loss += loss.item()
       all_preds.extend(torch.argmax(outputs, 1).cpu().numpy())
       all_labels.extend(labels.cpu().numpy())


   acc = accuracy_score(all_labels, all_preds)
   f1 = f1_score(all_labels, all_preds, average='weighted')
   print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")
   train_losses.append(running_loss/len(train_loader))


torch.save(model.state_dict(), model_path)
print(f"\n✅ Model saved to {model_path}")


model.eval()
test_preds, test_labels = [], []


with torch.no_grad():
   for images, labels in test_loader:
       images, labels = images.to(device), labels.to(device)
       outputs = model(images)
       preds = torch.argmax(outputs, 1)
       test_preds.extend(preds.cpu().numpy())
       test_labels.extend(labels.cpu().numpy())


test_acc = accuracy_score(test_labels, test_preds)
test_f1 = f1_score(test_labels, test_preds, average='weighted')
print(f"\nTest Accuracy: {test_acc:.4f} | Test F1: {test_f1:.4f}")


cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
           xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.show()


plt.figure(figsize=(8,5))
plt.plot(range(1, epochs+1), train_losses, marker='o')
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()


img_path = "C:\\Users\\User\\Downloads\\Plant Disease Detection\\test\\fc759d3f-64c7-4e45-9a0c-5a2f07fd1055___RS_LB 3030.JPG"
img = Image.open(img_path).convert("RGB")

img_tensor = test_transform(img).unsqueeze(0).to(device)

model.eval()
with torch.no_grad():
    output = model(img_tensor)
    _, pred = torch.max(output, 1)
    predicted_class = class_names[pred.item()]
    print(f"✅ Predicted Disease/Class: {predicted_class}")

plt.imshow(img)
plt.title(f"Predicted: {predicted_class}")
plt.axis('off')
plt.show()

