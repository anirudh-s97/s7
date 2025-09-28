import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, num_classes=10, dropout_rate=0.05):
        super(CNN, self).__init__()
        
        # Block 1: 4 kernels (1 -> 4 channels)
        self.conv1 = nn.Sequential(nn.Conv2d(1, 8, kernel_size=3, padding=0), nn.BatchNorm2d(8), nn.ReLU()) #26
        self.conv2 = nn.Sequential(nn.Conv2d(8, 12, kernel_size=3, padding=0), nn.BatchNorm2d(12), nn.ReLU()) #24
        self.conv3 = nn.Sequential(nn.Conv2d(12, 16, kernel_size=3, padding=0), nn.BatchNorm2d(16), nn.ReLU()) #22
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Sequential(nn.Conv2d(16, 16, kernel_size=3, padding=0), nn.BatchNorm2d(16), nn.ReLU()) # 11
        self.conv5 = nn.Sequential(nn.Conv2d(16, 20, kernel_size=3, padding=0), nn.BatchNorm2d(20), nn.ReLU()) # 9
        self.conv6 = nn.Sequential(nn.Conv2d(20, 20, kernel_size=3, padding=0), nn.BatchNorm2d(20), nn.ReLU()) # 7
        self.conv7 = nn.Sequential(nn.Conv2d(20, 24, kernel_size=3, padding=1), nn.BatchNorm2d(24), nn.ReLU()) # 5
        self.conv8 = nn.Sequential(nn.Conv2d(24, 10, kernel_size=1, padding=0), ) # 7
        self.gap = nn.Sequential(
            nn.AvgPool2d(kernel_size=5)
        ) # output_size = 1


        self.dropout = nn.Dropout(dropout_rate)

    
    def forward(self, x):
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.dropout(x)
        x = self.conv3(x)
        x = self.dropout(x)
        x = self.pool1(x)
        x = self.conv4(x)
        x = self.dropout(x)
        x = self.conv5(x)
        x = self.dropout(x)
        x = self.conv6(x)
        x = self.dropout(x)
        x = self.conv7(x)
        x = self.gap(x)
        x = self.conv8(x)
        x = x.view(-1, 10)
        return F.log_softmax(x, dim=-1)

def count_parameters(model):
    """Count the number of parameters in a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print(f"Model size (approx): {total_params * 4 / 1e6:.2f} MB")
    
    return total_params, trainable_params

def get_model_summary(model, input_size=(1, 1, 28, 28)):
    """Get a detailed summary of the model architecture"""
    print(f"\n{'='*60}")
    print(f"Model Architecture: {model.__class__.__name__}")
    print(f"Input Size: {input_size}")
    print(f"{'='*60}")
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    
    # Print layer details
    print(f"\n{'Layer':<25} {'Type':<15} {'Parameters':<15}")
    print("-" * 55)
    
    total_layer_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                layer_type = module.__class__.__name__
                print(f"{name:<25} {layer_type:<15} {params:,}")
                total_layer_params += params
    
    print("-" * 55)
    print(f"{'Total':<25} {'':<15} {total_layer_params:,}")
    
    return model

# Example usage
if __name__ == "__main__":
    # Test the modified CNN model for MNIST
    print("Testing CNN model for MNIST dataset:")
    cnn_model = CNN(num_classes=10)
    get_model_summary(cnn_model)
    
    # Test forward pass with MNIST-like input
    print("\n" + "="*60)
    print("Testing forward pass:")
    dummy_input = torch.randn(1, 1, 28, 28)  # MNIST format: 1 channel, 28x28
    print("Shape of dummy input:", dummy_input.shape)
    
    cnn_output = cnn_model(dummy_input)
    print(f"CNN output shape: {cnn_output.shape}")
    print("Forward pass successful!")
    