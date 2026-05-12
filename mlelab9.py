
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC


digits = load_digits()
X = digits.data
y = digits.target


X = X / 16.0


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


pca = PCA().fit(X_train)

# Plot explained variance
plt.figure(figsize=(8,5))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Explained Variance by PCA")
plt.grid()
plt.show()


pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Original shape:", X_train.shape)
print("Reduced shape:", X_train_pca.shape)

X_reconstructed = pca.inverse_transform(X_test_pca)


plt.figure(figsize=(8,4))
for i in range(5):
    # Original
    plt.subplot(2,5,i+1)
    plt.imshow(X_test[i].reshape(8,8), cmap='gray')
    plt.title("Orig")
    plt.axis('off')
    
    # Reconstructed
    plt.subplot(2,5,i+6)
    plt.imshow(X_reconstructed[i].reshape(8,8), cmap='gray')
    plt.title("Recon")
    plt.axis('off')

plt.suptitle("Original vs Reconstructed Images")
plt.show()

model = SVC()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc_without_pca = accuracy_score(y_test, y_pred)
print("Accuracy without PCA:", acc_without_pca)


model_pca = SVC()
model_pca.fit(X_train_pca, y_train)
y_pred_pca = model_pca.predict(X_test_pca)

acc_with_pca = accuracy_score(y_test, y_pred_pca)
print("Accuracy with PCA:", acc_with_pca)