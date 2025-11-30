import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

DATA_DIR = './train/' 

IMG_SIZE = 50 

MAX_SAMPLES = 2000 

def load_data(data_dir, img_size, max_samples):
    """Loads, resizes, and flattens images into feature vectors."""
    data = []
    
    all_files = os.listdir(data_dir)

    np.random.shuffle(all_files)
    
    cat_count = 0
    dog_count = 0
    
    print("Loading and preprocessing images...")
  
    for file_name in tqdm(all_files):
        if not file_name.endswith('.jpg'):
            continue
        
        if 'cat' in file_name:
            label = 0 # Cat
            if cat_count >= max_samples // 2: continue
            cat_count += 1
        elif 'dog' in file_name:
            label = 1 # Dog
            if dog_count >= max_samples // 2: continue
            dog_count += 1
        else:
            continue
            
        if cat_count + dog_count > max_samples:
            break

        path = os.path.join(data_dir, file_name)
        
        try:
        
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            
            
            img = cv2.resize(img, (img_size, img_size))
            
            feature_vector = img.flatten()
            
            data.append([feature_vector, label])
            
        except Exception:
           
            continue

    X = np.array([item[0] for item in data])
    y = np.array([item[1] for item in data])
    
   
    X = X / 255.0
    
    return X, y

def train_and_evaluate_svm(X, y):
    """Splits data, trains the SVM model, and prints performance metrics."""
    print("\n--- Starting SVM Classification ---")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Total Samples Loaded: {len(X)}")
    print(f"Training Samples: {len(X_train)}")
    print(f"Testing Samples: {len(X_test)}")
    
   
    model = SVC(kernel='rbf', C=1.0, random_state=42)
 
    print("\nTraining SVM model...")
    # 
    model.fit(X_train, y_train)
    print("Training complete.")

    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    return model


if __name__ == "__main__":
    
    if not os.path.isdir(DATA_DIR):
        print("🚨 Data Directory Not Found!")
        print(f"Please ensure the path '{DATA_DIR}' exists and contains the extracted image files.")
    else:
       
        X_features, y_labels = load_data(DATA_DIR, IMG_SIZE, MAX_SAMPLES)
        
        if len(X_features) == 0:
            print("No data was loaded. Check your DATA_DIR path and file contents.")
        else:
          
            svm_model = train_and_evaluate_svm(X_features, y_labels)