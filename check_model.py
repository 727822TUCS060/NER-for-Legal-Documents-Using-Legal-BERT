# check_model_simple.py
import os
import json

def check_model_files(model_path):
    print(f"Checking model directory: {model_path}")
    
    if not os.path.exists(model_path):
        print("❌ Model directory does not exist!")
        return False
    
    files = os.listdir(model_path)
    print("📁 Files in model directory:")
    for file in files:
        print(f"  - {file}")
    
    # Check for essential files (support both formats)
    model_files = ['pytorch_model.bin', 'model.safetensors']
    config_files = ['config.json']
    
    has_model_file = any(file in files for file in model_files)
    has_config_file = any(file in files for file in config_files)
    
    if not has_model_file:
        print("❌ No model file found (looking for pytorch_model.bin or model.safetensors)")
        return False
    
    if not has_config_file:
        print("❌ No config file found")
        return False
    
    print("✅ All essential files found!")
    
    # Read config to understand the model
    try:
        with open(os.path.join(model_path, 'config.json'), 'r') as f:
            config = json.load(f)
        print(f"✅ Model type: {config.get('model_type', 'unknown')}")
        print(f"✅ Number of labels: {config.get('num_labels', 'unknown')}")
        if 'id2label' in config:
            print(f"✅ Label mapping: {config['id2label']}")
        return True
    except Exception as e:
        print(f"❌ Error reading config: {e}")
        return False

if __name__ == "__main__":
    check_model_files("./ner_legal_model_final")