from PIL import Image
import numpy as np
import os
import random
import matplotlib.pyplot as plt

# Loads images and annotations for the machine learning models to use
# Additionally converts size of images to 128x128 for the model to make use of
def load_images_and_counts(image_folder, annotation_folder, target_size=(128, 128)):
    images, counts = [], []
    for i in range(1, 51):
        image_path = os.path.join(image_folder, f"{i}.jpg")
        annotation_path = os.path.join(annotation_folder, f"{i}_ann.npy")
        if os.path.exists(image_path) and os.path.exists(annotation_path):
            image = Image.open(image_path).convert('L').resize(target_size)
            images.append(np.array(image))
            count = np.load(annotation_path).shape[0]
            counts.append(count)
    return np.array(images), np.array(counts, dtype=np.float32)


#################### NEURAL NETWORK ####################

# Activation and loss functions for Neural Network
def relu(x): return np.maximum(0, x)
def relu_derivative(x): return (x > 0).astype(float)
def mse_loss(pred, target): return np.mean((pred - target) ** 2)
def mse_loss_derivative(pred, target): return 2 * (pred - target) / len(target)

# Neural network with dropout, L2 regularization, and Adam optimizer
class CrowdCounterNN:
    def __init__(self, input_size, hidden_size, dropout_rate=0.3, reg_lambda=0.01, learning_rate=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((hidden_size, 1))
        self.W2 = np.random.randn(1, hidden_size) * np.sqrt(2. / hidden_size)
        self.b2 = np.zeros((1, 1))

        self.dropout_rate = dropout_rate
        self.reg_lambda = reg_lambda
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

        self.m_W1 = np.zeros_like(self.W1)
        self.v_W1 = np.zeros_like(self.W1)
        self.m_b1 = np.zeros_like(self.b1)
        self.v_b1 = np.zeros_like(self.b1)
        self.m_W2 = np.zeros_like(self.W2)
        self.v_W2 = np.zeros_like(self.W2)
        self.m_b2 = np.zeros_like(self.b2)
        self.v_b2 = np.zeros_like(self.b2)

    def forward(self, x, training=True):
        self.Z1 = np.dot(self.W1, x) + self.b1
        self.A1 = relu(self.Z1)
        if training:
            self.dropout_mask = (np.random.rand(*self.A1.shape) > self.dropout_rate).astype(float)
            self.A1 *= self.dropout_mask / (1.0 - self.dropout_rate)
        self.Z2 = np.dot(self.W2, self.A1) + self.b2
        return self.Z2

    def backward(self, x, y, output):
        m = x.shape[1]
        dZ2 = output - y
        dW2 = (1 / m) * np.dot(dZ2, self.A1.T) + self.reg_lambda * self.W2
        db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

        dA1 = np.dot(self.W2.T, dZ2)
        dA1 *= self.dropout_mask / (1.0 - self.dropout_rate)
        dZ1 = dA1 * relu_derivative(self.Z1)
        dW1 = (1 / m) * np.dot(dZ1, x.T) + self.reg_lambda * self.W1
        db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

        self.t += 1
        for param, dparam, m_param, v_param in zip(
            [self.W1, self.b1, self.W2, self.b2],
            [dW1, db1, dW2, db2],
            [self.m_W1, self.m_b1, self.m_W2, self.m_b2],
            [self.v_W1, self.v_b1, self.v_W2, self.v_b2]
        ):
            m_param[:] = self.beta1 * m_param + (1 - self.beta1) * dparam
            v_param[:] = self.beta2 * v_param + (1 - self.beta2) * (dparam ** 2)

            m_hat = m_param / (1 - self.beta1 ** self.t)
            v_hat = v_param / (1 - self.beta2 ** self.t)

            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def train(self, X, y, X_val, y_val, epochs=50):
        self.train_loss_history = []
        self.val_loss_history = []
        for epoch in range(epochs):
            losses = []
            for i in range(X.shape[0]):
                x = X[i].reshape(-1, 1) / 255.0
                target = np.array([[y[i]]])
                output = self.forward(x, training=True)
                loss = mse_loss(output, target)
                self.backward(x, target, output)
                losses.append(loss)

            val_preds = self.predict(X_val)
            val_loss = mse_loss(val_preds, y_val.reshape(-1, 1))
            train_loss = np.mean(losses)

            self.train_loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)

            print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")


    def predict(self, X):
        preds = []
        for i in range(X.shape[0]):
            x = X[i].reshape(-1, 1) / 255.0
            output = self.forward(x, training=False)
            preds.append(output.item())
        return np.array(preds)

# Load dataset from folders setup during organization step
image_folder = './data/images'
annotation_folder = './data/annotations'
X, y = load_images_and_counts(image_folder, annotation_folder, target_size=(128, 128))

# Normalize target counts
y_max = np.max(y)
y = y / y_max

# Train/test split
indices = list(range(len(X)))
random.shuffle(indices)
split_idx = int(0.7 * len(indices))
train_idx, val_idx = indices[:split_idx], indices[split_idx:]
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

# Initialize and train model
input_size = 128 * 128
hidden_size = 128
model = CrowdCounterNN(input_size=input_size, hidden_size=hidden_size, dropout_rate=0.3, reg_lambda=0.01)
model.train(X_train, y_train, X_val, y_val, epochs=10)

# Predict and scale back
preds = model.predict(X_val) * y_max

# Plot training and validation loss
plt.figure(figsize=(10, 6))
plt.plot(model.train_loss_history, label='Training Loss')
plt.plot(model.val_loss_history, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training and Validation Loss Over Epochs')
plt.legend()
plt.grid(True)
plt.show()

# De-normalize predictions
actual_counts = y_val * y_max
predicted_counts = preds

# Setup bar plot
num_samples_to_plot = min(50, len(actual_counts))
indices_to_plot = np.arange(num_samples_to_plot)

# Create bar plot
bar_width = 0.4
plt.figure(figsize=(12, 6))
plt.bar(indices_to_plot - bar_width/2, actual_counts[:num_samples_to_plot], width=bar_width, label='Actual', color='skyblue')
plt.bar(indices_to_plot + bar_width/2, predicted_counts[:num_samples_to_plot], width=bar_width, label='Predicted', color='orange')
plt.xlabel('Sample Index')
plt.ylabel('Crowd Count')
plt.title('Actual vs Predicted Crowd Counts')
plt.xticks(indices_to_plot)
plt.legend()
plt.grid(axis='y')
plt.tight_layout()
plt.show()



#################### NAIVE BAYES ####################

# Extract usable features for naive bayes
def extract_features(images):
    features = []
    for img in images:
        norm_img = img / 255.0
        features.append([
            np.mean(norm_img),
            np.std(norm_img),
            np.max(norm_img),
            np.min(norm_img),
            np.median(norm_img)
        ])
    return np.array(features)

# Discretize targets
def discretize_targets(counts, bins=3):
    return np.digitize(counts, np.histogram(counts, bins=bins)[1][1:])

# Naive bayes classifier
class NaiveBayesClassifier:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.priors = {cls: np.mean(y == cls) for cls in self.classes}
        self.means = {}
        self.vars = {}
        for cls in self.classes:
            X_cls = X[y == cls]
            self.means[cls] = np.mean(X_cls, axis=0)
            self.vars[cls] = np.var(X_cls, axis=0) + 1e-6

    def predict(self, X):
        preds = []
        for x in X:
            posteriors = []
            for cls in self.classes:
                prior = np.log(self.priors[cls])
                likelihood = -0.5 * np.sum(np.log(2 * np.pi * self.vars[cls]))
                likelihood -= 0.5 * np.sum(((x - self.means[cls]) ** 2) / self.vars[cls])
                posteriors.append(prior + likelihood)
            preds.append(np.argmax(posteriors))
        return np.array(preds)

# Extract features
features = extract_features(X)
class_labels = discretize_targets(y * y_max, bins=3)

# Train/test split
split_idx = int(0.8 * len(features))
X_train_feats, X_test_feats = features[:split_idx], features[split_idx:]
y_train_class, y_test_class = class_labels[:split_idx], class_labels[split_idx:]

# Train and evaluate Naive Bayes
nb = NaiveBayesClassifier()
nb.fit(X_train_feats, y_train_class)
y_pred_class = nb.predict(X_test_feats)



#################### EVALUATION METRICS ####################

# Accuracy
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# Precision
def precision(y_true, y_pred, average='weighted'):
    classes = np.unique(y_true)
    precisions = []
    for cls in classes:
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        if tp + fp == 0:
            precisions.append(0)
        else:
            precisions.append(tp / (tp + fp))

    if average == 'weighted':
        class_counts = [np.sum(y_true == cls) for cls in classes]
        total_count = len(y_true)
        weighted_precision = np.sum([precisions[i] * class_counts[i] for i in range(len(classes))]) / total_count
        return weighted_precision
    else:
        return np.mean(precisions)

# Recall
def recall(y_true, y_pred, average='weighted'):
    classes = np.unique(y_true)
    recalls = []
    for cls in classes:
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        if tp + fn == 0:
            recalls.append(0)
        else:
            recalls.append(tp / (tp + fn))

    if average == 'weighted':
        class_counts = [np.sum(y_true == cls) for cls in classes]
        total_count = len(y_true)
        weighted_recall = np.sum([recalls[i] * class_counts[i] for i in range(len(classes))]) / total_count
        return weighted_recall
    else:
        return np.mean(recalls)

# F1 Score
def f1_score(y_true, y_pred, average='weighted'):
    precision_val = precision(y_true, y_pred, average)
    recall_val = recall(y_true, y_pred, average)
    if precision_val + recall_val == 0:
        return 0
    return 2 * (precision_val * recall_val) / (precision_val + recall_val)

# Use evaluation metrics to evaluate naive bayes classifier
accuracy_nb = accuracy(y_test_class, y_pred_class)
precision_nb = precision(y_test_class, y_pred_class, average='weighted')
recall_nb = recall(y_test_class, y_pred_class, average='weighted')
f1_nb = f1_score(y_test_class, y_pred_class, average='weighted')

# Print Evaluation results
print(f"\nNaïve Bayes Evaluation Metrics:")
print(f"Accuracy: {accuracy_nb:.4f}")
print(f"Precision: {precision_nb:.4f}")
print(f"Recall: {recall_nb:.4f}")
print(f"F1 Score: {f1_nb:.4f}")



#################### CATEGORICAL HMM ####################

class CategoricalHMM:
    def __init__(self, n_states, n_obs):
        self.n_states = n_states
        self.n_obs = n_obs
        self.init_probs = np.full(n_states, 1.0 / n_states)
        self.trans_probs = np.full((n_states, n_states), 1.0 / n_states)
        self.emit_probs = np.full((n_states, n_obs), 1.0 / n_obs)

    def fit(self, observations, n_iter=10):
        T = len(observations)
        observations = observations.flatten()

        # Initialize with random seed for reproducability
        np.random.seed(123)
        self.init_probs = np.random.dirichlet(np.ones(self.n_states))
        self.trans_probs = np.array([np.random.dirichlet(np.ones(self.n_states)) for _ in range(self.n_states)])
        self.emit_probs = np.array([np.random.dirichlet(np.ones(self.n_obs)) for _ in range(self.n_states)])

    def decode(self, observations):
        T = len(observations)
        observations = observations.flatten()
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)

        for s in range(self.n_states):
            delta[0, s] = self.init_probs[s] * self.emit_probs[s, observations[0]]

        for t in range(1, T):
            for s in range(self.n_states):
                prob = delta[t - 1] * self.trans_probs[:, s]
                psi[t, s] = np.argmax(prob)
                delta[t, s] = np.max(prob) * self.emit_probs[s, observations[t]]

        states = np.zeros(T, dtype=int)
        states[T - 1] = np.argmax(delta[T - 1])
        for t in reversed(range(1, T)):
            states[t - 1] = psi[t, states[t]]

        return states

# Apply to data
class_labels = np.clip(class_labels, 0, 2)
obs_seq = class_labels.reshape(-1, 1)

# Initialize and fit HMM
hmm = CategoricalHMM(n_states=3, n_obs=3)
hmm.fit(obs_seq, n_iter=10)

# Decode hidden states
hidden_states = hmm.decode(obs_seq)

# Print results
print("HMM predicted hidden state:", hidden_states)



#################### ATE BACKDOOR ESTIMATION ####################

def estimate_ate_backdoor(Z, A, Y):
    ate = 0.0
    for z_val in np.unique(Z):
        idx_z = (Z == z_val)
        p_z = np.mean(idx_z)
        if p_z == 0:
            continue
        y1 = np.mean(Y[idx_z & (A == 1)])
        y0 = np.mean(Y[idx_z & (A == 0)])
        ate += (y1 - y0) * p_z
    return ate

# Image brightness confounder
flat_means = np.array([img.mean() for img in X])
median_mean = np.median(flat_means)
Z = (flat_means >= median_mean).astype(int)

# Image contrast treatment
flat_stds = np.array([img.std() for img in X])
median_std = np.median(flat_stds)
A = (flat_stds >= median_std).astype(int)

# Image crowd counts outcome
counts = y * y_max
median_count = np.median(counts)
Y = (counts >= median_count).astype(int)

# Estimate ATE backdoor adjustment
ate = estimate_ate_backdoor(Z, A, Y)
print(f"Estimated ATE using Backdoor Adjustment: {ate:.4f}")

# Print Binary Conversion
print("Binary Conversion:", Y)
