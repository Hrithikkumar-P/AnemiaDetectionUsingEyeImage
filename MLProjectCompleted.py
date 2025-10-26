#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('pip install tensorflow numpy pandas matplotlib scikit-learn joblib matplotlib seaborn')


# In[ ]:


pip install opencv-python


# In[ ]:


import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set paths
original_data_dir = 'C:\\MLProject\\Input_Img'
augmented_data_dir = 'C:\\MLProject\\Augment_Img'


os.makedirs(augmented_data_dir, exist_ok=True)

datagen = ImageDataGenerator(
    zoom_range=0.2,   
    horizontal_flip=True,
    rotation_range=20   
)

# for label in os.listdir(original_data_dir):
#     label_dir = os.path.join(original_data_dir, label)
#     if os.path.isdir(label_dir):
#         os.makedirs(os.path.join(augmented_data_dir, label), exist_ok=True)

#         for img_name in os.listdir(label_dir):
#             img_path = os.path.join(label_dir, img_name)
#             img = cv2.imread(img_path)
#             img = cv2.resize(img, (1000, 1000))  # Resizing for ResNet50

#             img_array = np.expand_dims(img, axis=0)
#             i = 0

#             for batch in datagen.flow(img_array, batch_size=1):
#                 i += 1
#                 augmented_img = batch[0].astype(np.uint8)
#                 augmented_img_path = os.path.join(augmented_data_dir, label, f'aug_{i}_{img_name}')
#                 cv2.imwrite(augmented_img_path, augmented_img)
#                 if i >= 10:  # Limit to 10 augmentations per image
#                     break


# In[ ]:


import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load ResNet50 model for feature extraction
model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

# Set up the data generator for augmented images
datagen = ImageDataGenerator(rescale=1.0/255)

# Load the augmented images
feature_data = []
labels = []

for label in os.listdir(augmented_data_dir):
    label_dir = os.path.join(augmented_data_dir, label)
    for img_name in os.listdir(label_dir):
        img_path = os.path.join(label_dir, img_name)
        img = tf.keras.utils.load_img(img_path, target_size=(1000, 1000))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        features = model.predict(img_array)
        feature_data.append(features.flatten())
        labels.append(label)

# Convert to numpy arrays
X = np.array(feature_data)
y = np.array(labels)


# In[ ]:


import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the SVM model
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# Predictions
y_pred = svm_model.predict(X_test)

# Print classification report and confusion matrix
print(classification_report(y_test, y_pred))
conf_matrix = confusion_matrix(y_test, y_pred)

# Visualize confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()



# In[ ]:


import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Assuming X is 2D (you can use PCA or any other dimensionality reduction if X has more dimensions)
# For simplicity, let's assume X has shape (n_samples, 2)

# Encode labels as numeric values (if labels are strings)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Plot the points
plt.figure(figsize=(10, 7))

# Scatter plot with points colored based on their labels
scatter = plt.scatter(X[:, 0], X[:, 1], c=y_encoded, cmap='coolwarm', marker='o', alpha=0.7)

# Add colorbar to show the class labels
plt.colorbar(scatter, ticks=[0, 1], label=label_encoder.classes_)  # If only two classes

# Label the axes
plt.xlabel('Feature-1')
plt.ylabel('Feature-2')
plt.title('Scatter Plot comparing Feature-1 and 2')

plt.show()


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# If X has more than 3 dimensions, reduce it to 3 using PCA
if X_scaled.shape[1] > 3:
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
else:
    X_pca = X_scaled  # Use original data if already 3D

# Encode labels as numeric values
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train an SVM classifier
svm_clf = SVC(kernel='linear')
svm_clf.fit(X_pca, y_encoded)

# Create a 3D plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot with points colored based on their labels
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=y_encoded, cmap='coolwarm', marker='o', alpha=0.7)

# Create a grid of points to plot the decision surface
xx, yy = np.meshgrid(np.linspace(X_pca[:, 0].min(), X_pca[:, 0].max(), 50),
                     np.linspace(X_pca[:, 1].min(), X_pca[:, 1].max(), 50))

# Calculate the separating plane's z-coordinates
# Use only the first two features for the plane, and plot it as a line
z = (-svm_clf.coef_[0][0] * xx - svm_clf.coef_[0][1] * yy - svm_clf.intercept_[0]) / svm_clf.coef_[0][2]

# Plot the separating plane as a line
ax.plot_surface(xx, yy, z, color='yellow', alpha=0.5, rstride=100, cstride=100)

# Draw a line at the decision boundary (the line that separates the classes)
ax.plot_surface(xx, yy, z, color='yellow', alpha=0.7)

# Add colorbar to show the class labels
plt.colorbar(scatter, ticks=[0, 1], label=label_encoder.classes_)

# Label the axes
ax.set_xlabel()
ax.set_ylabel()
ax.set_zlabel()
plt.title('3D Scatter Plot')

# Set the view angle (elevation and azimuth)
ax.view_init(elev=-15, azim=-20)  # Adjusting for a better view of the separation line

plt.show()


# In[ ]:


from sklearn.model_selection import train_test_split, cross_val_score
cv_accuracies = cross_val_score(SVC(C=1, kernel='linear'), X, y, cv=5)
print("Cross-Validation Accuracy:", cv_accuracies)


# In[ ]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Create a DataFrame for visualization
df = pd.DataFrame({'label': y})

# Plot class distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='label', order=df['label'].value_counts().index)
plt.title('Class Distribution of Labels')
plt.xlabel('Labels')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()


# In[ ]:





# In[ ]:


import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Use your existing X and y
# X = ...
# y = ...

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Random Forest Classifier
rf_clf = rf_clf = RandomForestClassifier(
    n_estimators=100,      # Number of trees in the forest
    max_depth=None,        # Maximum depth of the tree
    min_samples_split=2,   # Minimum number of samples required to split an internal node
    min_samples_leaf=1,    # Minimum number of samples required to be at a leaf node
    random_state=42         # For reproducibility
)
rf_clf.fit(X_train, y_train)

# Predictions
y_pred = rf_clf.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Model: Random Forest Classifier")
print(f"Accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  xticklabels=['Affected', 'Non_Affected'], yticklabels=['Affected', 'Non_Affected'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix for Random Forest Classifier')
plt.show()


# In[ ]:


import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Gradient Boosting Classifier
gb_clf = gb_clf = GradientBoostingClassifier(
    n_estimators=100,       # Number of boosting stages to be run
    learning_rate=0.1,      # Shrinkage factor
    max_depth=3,            # Maximum depth of the individual estimators
    min_samples_split=2,    # Minimum number of samples required to split an internal node
    min_samples_leaf=1,     # Minimum number of samples required to be at a leaf node
    random_state=42          # For reproducibility
)

gb_clf.fit(X_train, y_train)

# Predictions
y_pred = gb_clf.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# print("Model: Gradient Boosting Classifier")
# print(f"Accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  xticklabels=['Affected', 'Non_Affected'], yticklabels=['Affected', 'Non_Affected'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix for Gradient Boosting Classifier')
plt.show()


# In[ ]:


pip install Pillow

