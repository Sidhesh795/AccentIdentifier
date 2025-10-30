"""
Model configuration and architecture definitions
"""

class ModelConfig:
    """Model configuration class"""
    
    def __init__(self, config):
        """Initialize configuration"""
        model_config = config.get('model', {})
        self.type = model_config.get('type', 'neural_network')
        self.epochs = model_config.get('epochs', 100)
        self.batch_size = model_config.get('batch_size', 32)
        self.learning_rate = model_config.get('learning_rate', 0.001)
        self.test_size = model_config.get('test_size', 0.2)
        self.val_size = model_config.get('val_size', 0.1)
        
    def __str__(self):
        return (
            f"ModelConfig:\n"
            f"  Model Type: {self.type}\n"
            f"  Epochs: {self.epochs}\n"
            f"  Batch Size: {self.batch_size}\n"
            f"  Learning Rate: {self.learning_rate}\n"
            f"  Test Size: {self.test_size}\n"
            f"  Val Size: {self.val_size}\n"
        )