import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# --- CONFIGURATION ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
save_folder = r"D:\CARLA_0.9.16\training_images"
checkpoint_path = 'carla_unet_checkpoint.pth'
print(f"Using compute device: {device}")

# --- THE DATASET LOADER ---
class CarlaCustomDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.target_colors = [
            np.array([157, 234, 50]),   # Class 1: Lane markings (Yellow)
            np.array([107, 142, 35]),   # Class 2: Trees/Vegetation (Green)
            np.array([0, 0, 142]),      # Class 3: Vehicles (Blue)
            np.array([244, 35, 232])    # Class 4: Sidewalks/Footpath (Light Pink)
        ]
        self.samples = []
        for file in os.listdir(image_dir):
            if file.startswith("normal_"):
                semantic_file = file.replace("normal_", "semantic_")
                if os.path.exists(os.path.join(image_dir, semantic_file)):
                    self.samples.append((file, semantic_file))
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)), 
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, mask_name = self.samples[idx]
        image = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")
        image = self.transform(image)
        mask_img = Image.open(os.path.join(self.image_dir, mask_name)).convert("RGB")
        mask_img = mask_img.resize((256, 256), Image.Resampling.NEAREST)
        mask_np = np.array(mask_img)
        class_mask = np.zeros((256, 256), dtype=np.int64)
        for class_idx, color in enumerate(self.target_colors, start=1):
            matches = np.all(mask_np == color, axis=-1)
            class_mask[matches] = class_idx
        return image, torch.from_numpy(class_mask)

# --- THE U-NET ARCHITECTURE (Upgraded standard U-Net with skip connections) ---
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class StandardUNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.inc = ConvBlock(3, 16)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(16, 32))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(32, 64))
        
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv_up1 = ConvBlock(64, 32)
        
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.conv_up2 = ConvBlock(32, 16)
        
        self.outc = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        
        u1 = self.up1(x3)
        u1 = torch.cat([u1, x2], dim=1)
        u1 = self.conv_up1(u1)
        
        u2 = self.up2(u1)
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.conv_up2(u2)
        
        return self.outc(u2)

# --- EXECUTION & TRAINING LOOP ---
dataset = CarlaCustomDataset(save_folder)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
model = StandardUNet(num_classes=5).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Add class weights to penalize incorrect minority predictions heavily
weights = torch.tensor([0.2, 15.0, 0.5, 5.0, 2.0], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

# Load Checkpoint if it exists
if os.path.exists(checkpoint_path):
    print(f"Loading previous brain from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])

epochs = 10
print(f"Starting training on {len(dataset)} images...")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for batch_idx, (images, masks) in enumerate(dataloader):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch {epoch+1} | Progress: {batch_idx+1}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
    print(f"\n*** END OF EPOCH {epoch+1} | Avg Loss: {running_loss/len(dataloader):.4f} ***")

# Save final state
torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}, checkpoint_path)
print("Training Complete. Model Saved.")