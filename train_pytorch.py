# Model Training
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Create a class for the Neural Network model
class DigitRecognizer(nn.Module):
    def __init__(self):
        super(DigitRecognizer, self).__init__() # Initialize the nn.Module class to create our individual class.
        # Convolutional Neural Network Layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3) # Input layer
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3) # Intermediate layer that extracts features from the input image.
        self.pool = nn.MaxPool2d(2, 2) # Reduce the size of the image (2x2 becomes a single pixel)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x = self.relu(self.fc1(x))
        x = self.softmax(self.fc2(x))
        return x

# Prepare Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Normalize to [-1, 1]
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Initialise model, loss and optimizer
model = DigitRecognizer().to(device) # Create a neural network and load to device
criterion = nn.NLLLoss() # Negative Log-Likelihood loss
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
epochs = 10
print('Starting training...')

for epoch in range(epochs):
    running_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
    
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}')

# Save model

torch.save(model.state_dict(), 'mnist_cnn.pth')
print('Model saved as mnist_cnn.pth')



