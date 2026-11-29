# %% [markdown]
# # SVHN image enhancement with a conditional GAN (pix2pix-style)
# 
# Degraded input (2x downsampled + upsampled blur, darkened, strong Gaussian noise) -> U-Net generator -> enhanced image.
# The discriminator is conditional: it sees (degraded input, image) pairs.
# 
# The generator with the best validation PSNR is kept (not the last epoch), training stops early once
# validation PSNR stops improving, and a fixed set of test images is saved at several epochs so the
# progress is visible.

# %%
import os, time
import numpy as np
import scipy.io
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model

tf.random.set_seed(42)
np.random.seed(42)
os.makedirs("results", exist_ok=True)

# %%
# Create data directory and download the SVHN cropped dataset (.mat files)
import os
import urllib.request

os.makedirs("data", exist_ok=True)

urls = {
    "data/train_32x32.mat": "http://ufldl.stanford.edu/housenumbers/train_32x32.mat",
    "data/test_32x32.mat": "http://ufldl.stanford.edu/housenumbers/test_32x32.mat"
}

for filepath, url in urls.items():
    if not os.path.exists(filepath):
        print(f"Downloading {url} to {filepath}...")
        urllib.request.urlretrieve(url, filepath)
        print("Download complete.")
    else:
        print(f"{filepath} already exists.")

# %%
# SVHN cropped digits (http://ufldl.stanford.edu/housenumbers/), stored as (32, 32, 3, N)
train_mat = scipy.io.loadmat("/content/data/train_32x32.mat")
test_mat = scipy.io.loadmat("/content/data/test_32x32.mat")

x_train = np.transpose(train_mat["X"], (3, 0, 1, 2))   # -> (N, 32, 32, 3)
x_test = np.transpose(test_mat["X"], (3, 0, 1, 2))
del train_mat, test_mat

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

# Hyperparameters
EPOCHS = int(os.environ.get("EPOCHS", 50))
BATCH_SIZE = 64
LAMBDA_L1 = 100
PATIENCE = 6                                   # stop after this many epochs without a val PSNR improvement
SNAPSHOT_EPOCHS = {1, 3, 5, 10, 15, 20, 25}    # epochs at which the fixed test samples are saved

# %%
np.random.shuffle(x_train)

VAL_SIZE = 8000
x_val = x_train[:VAL_SIZE]
x_train = x_train[VAL_SIZE:]

print("Training:", x_train.shape)
print("Validation:", x_val.shape)
print("Testing:", x_test.shape)

# %%
x_train = (x_train.astype("float32") / 127.5) - 1
x_val = (x_val.astype("float32") / 127.5) - 1
x_test = (x_test.astype("float32") / 127.5) - 1

# %%
# Degradation: lose resolution (32 -> 16 -> 32 bilinear), darken, then add strong sensor-like noise.
SCALE = 2
DARKEN = 0.5
NOISE_STD = 0.1

def degrade_images(images, seed=None):
    images = tf.convert_to_tensor(images)
    h, w = images.shape[1], images.shape[2]
    low_res = tf.image.resize(images, (h // SCALE, w // SCALE), method="area")
    blurry = tf.image.resize(low_res, (h, w), method="bilinear")
    dark = blurry * DARKEN
    if seed is None:
        noise = tf.random.normal(tf.shape(dark), mean=0, stddev=NOISE_STD)
    else:
        noise = tf.random.stateless_normal(tf.shape(dark), seed=seed, mean=0, stddev=NOISE_STD)
    return tf.clip_by_value(dark + noise, -1, 1)

# Fixed degradations for validation/test so metrics are reproducible.
# Training inputs are degraded on the fly (fresh noise every epoch).
val_input = degrade_images(x_val, seed=(1, 2))
test_input = degrade_images(x_test, seed=(3, 4))

# %%
def build_generator():
    inputs = layers.Input(shape=(32, 32, 3))

    # Encoder
    conv1 = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    conv1 = layers.Conv2D(32, 3, activation="relu", padding="same")(conv1)
    pool1 = layers.MaxPooling2D(2)(conv1)                                   # 16x16

    conv2 = layers.Conv2D(64, 3, activation="relu", padding="same")(pool1)
    conv2 = layers.Conv2D(64, 3, activation="relu", padding="same")(conv2)
    pool2 = layers.MaxPooling2D(2)(conv2)                                   # 8x8

    # Bottleneck
    bottleneck = layers.Conv2D(128, 3, activation="relu", padding="same")(pool2)
    bottleneck = layers.Conv2D(128, 3, activation="relu", padding="same")(bottleneck)

    # Decoder
    up1 = layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(bottleneck)  # 16x16
    up1 = layers.concatenate([up1, conv2])
    up1 = layers.Conv2D(64, 3, activation="relu", padding="same")(up1)

    up2 = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(up1)         # 32x32
    up2 = layers.concatenate([up2, conv1])
    up2 = layers.Conv2D(32, 3, activation="relu", padding="same")(up2)

    outputs = layers.Conv2D(3, 3, activation="tanh", padding="same")(up2)
    return Model(inputs, outputs, name="Generator")

generator = build_generator()
generator.summary()

# %%
def build_discriminator():
    # Conditional discriminator: judges whether `image` is a plausible clean version of `condition`.
    condition = layers.Input(shape=(32, 32, 3), name="degraded")
    image = layers.Input(shape=(32, 32, 3), name="image")
    x = layers.concatenate([condition, image])                              # 32x32x6

    x = layers.Conv2D(64, 4, strides=2, padding="same")(x)                  # 16x16
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.Conv2D(128, 4, strides=2, padding="same")(x)                 # 8x8
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.Conv2D(256, 4, strides=2, padding="same")(x)                 # 4x4
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.Dropout(0.3)(x)
    # PatchGAN-style output: a 4x4 grid of real/fake logits (no sigmoid)
    outputs = layers.Conv2D(1, 3, padding="same")(x)
    return Model([condition, image], outputs, name="Discriminator")

discriminator = build_discriminator()
discriminator.summary()

# %%
bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
g_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
d_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)   # slower D so it doesn't overpower G

# %%
@tf.function
def train_step(low_quality, real_images):
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake_images = generator(low_quality, training=True)

        real_output = discriminator([low_quality, real_images], training=True)
        fake_output = discriminator([low_quality, fake_images], training=True)

        # Discriminator loss (one-sided label smoothing on real labels)
        d_loss_real = bce(tf.ones_like(real_output) * 0.9, real_output)
        d_loss_fake = bce(tf.zeros_like(fake_output), fake_output)
        d_loss = d_loss_real + d_loss_fake

        # Generator loss = adversarial + LAMBDA * L1
        g_adv_loss = bce(tf.ones_like(fake_output), fake_output)
        g_recon_loss = tf.reduce_mean(tf.abs(real_images - fake_images))
        g_loss = g_adv_loss + LAMBDA_L1 * g_recon_loss

    g_gradients = gt.gradient(g_loss, generator.trainable_variables)
    d_gradients = dt.gradient(d_loss, discriminator.trainable_variables)
    g_optimizer.apply_gradients(zip(g_gradients, generator.trainable_variables))
    d_optimizer.apply_gradients(zip(d_gradients, discriminator.trainable_variables))

    return g_loss, g_adv_loss, g_recon_loss, d_loss

# %%
def to01(x):
    return (x + 1.0) / 2.0

def evaluate(degraded, clean, batch_size=500):
    """Returns MSE ([-1,1] scale), PSNR and SSIM ([0,1] scale) for degraded and enhanced images."""
    sums = {"mse_deg": 0.0, "mse_enh": 0.0, "psnr_deg": 0.0, "psnr_enh": 0.0, "ssim_deg": 0.0, "ssim_enh": 0.0}
    n = clean.shape[0]
    for i in range(0, n, batch_size):
        d = degraded[i:i + batch_size]
        c = clean[i:i + batch_size]
        e = generator(d, training=False)
        k = c.shape[0]
        sums["mse_deg"] += float(tf.reduce_mean(tf.square(c - d))) * k
        sums["mse_enh"] += float(tf.reduce_mean(tf.square(c - e))) * k
        sums["psnr_deg"] += float(tf.reduce_sum(tf.image.psnr(to01(c), to01(d), max_val=1.0)))
        sums["psnr_enh"] += float(tf.reduce_sum(tf.image.psnr(to01(c), to01(e), max_val=1.0)))
        sums["ssim_deg"] += float(tf.reduce_sum(tf.image.ssim(to01(c), to01(d), max_val=1.0)))
        sums["ssim_enh"] += float(tf.reduce_sum(tf.image.ssim(to01(c), to01(e), max_val=1.0)))
    return {k: v / n for k, v in sums.items()}

# %%
dataset = (
    tf.data.Dataset.from_tensor_slices(x_train)
    .shuffle(10000)
    .batch(BATCH_SIZE)
    .map(lambda real: (degrade_images(real), real), num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)

BEST_PATH = "results/svhn_generator.keras"
N_SAMPLES = 8
sample_input = test_input[:N_SAMPLES]
snapshots = {}                       # epoch -> generated samples (numpy)

history = {"g_loss": [], "g_adv": [], "g_l1": [], "d_loss": [], "val_l1": [], "val_psnr": []}
iter_g_losses, iter_d_losses = [], []
best_psnr, best_epoch, epochs_without_improvement = -np.inf, 0, 0

for epoch in range(1, EPOCHS + 1):
    start = time.time()
    g_l, g_a, g_r, d_l = [], [], [], []

    for low, real in dataset:
        gl, ga, gr, dl = train_step(low, real)
        g_l.append(gl); g_a.append(ga); g_r.append(gr); d_l.append(dl)

    iter_g_losses += [float(v) for v in g_l]
    iter_d_losses += [float(v) for v in d_l]

    val_gen = generator(val_input[:2000], training=False)
    val_l1 = float(tf.reduce_mean(tf.abs(val_gen - x_val[:2000])))
    val_psnr = float(tf.reduce_mean(tf.image.psnr(to01(x_val[:2000]), to01(val_gen), max_val=1.0)))

    history["g_loss"].append(float(tf.reduce_mean(g_l)))
    history["g_adv"].append(float(tf.reduce_mean(g_a)))
    history["g_l1"].append(float(tf.reduce_mean(g_r)))
    history["d_loss"].append(float(tf.reduce_mean(d_l)))
    history["val_l1"].append(val_l1)
    history["val_psnr"].append(val_psnr)

    if epoch in SNAPSHOT_EPOCHS:
        snapshots[epoch] = generator(sample_input, training=False).numpy()

    note = ""
    if val_psnr > best_psnr:
        best_psnr, best_epoch, epochs_without_improvement = val_psnr, epoch, 0
        generator.save(BEST_PATH)
        note = "  <- best, saved"
    else:
        epochs_without_improvement += 1

    print(
        f"Epoch {epoch}/{EPOCHS} ({time.time()-start:.0f}s) | "
        f"G: {history['g_loss'][-1]:.4f} (adv {history['g_adv'][-1]:.4f}, L1 {history['g_l1'][-1]:.4f}) | "
        f"D: {history['d_loss'][-1]:.4f} | val L1 {val_l1:.4f}, val PSNR {val_psnr:.2f} dB{note}",
        flush=True,
    )

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping: no val PSNR improvement for {PATIENCE} epochs.")
        break

# Always snapshot the last epoch too, then continue with the best generator.
snapshots.setdefault(epoch, generator(sample_input, training=False).numpy())
generator = tf.keras.models.load_model(BEST_PATH)
snapshots["best"] = generator(sample_input, training=False).numpy()
print(f"Best epoch: {best_epoch} (val PSNR {best_psnr:.2f} dB) -> loaded from {BEST_PATH}")

# %%
val_metrics = evaluate(val_input, x_val)
print("Validation Reconstruction Loss (L1):", float(tf.reduce_mean(tf.abs(generator(val_input[:2000], training=False) - x_val[:2000]))))
print(f"Validation PSNR: degraded {val_metrics['psnr_deg']:.2f} dB -> enhanced {val_metrics['psnr_enh']:.2f} dB")

# %%
epochs_axis = range(1, len(history["val_psnr"]) + 1)
plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.plot(epochs_axis, history["g_adv"], label="G adversarial")
plt.plot(epochs_axis, history["d_loss"], label="D loss")
plt.title("Adversarial losses (per epoch)")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(epochs_axis, history["g_l1"], label="Train L1")
plt.plot(epochs_axis, history["val_l1"], label="Val L1")
plt.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
plt.title("Reconstruction (L1)")
plt.xlabel("Epoch"); plt.ylabel("L1"); plt.legend(); plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(epochs_axis, history["val_psnr"], color="green")
plt.axvline(best_epoch, color="gray", linestyle="--")
plt.title("Validation PSNR")
plt.xlabel("Epoch"); plt.ylabel("dB"); plt.grid(True)

plt.tight_layout()
plt.savefig("results/svhn_losses.png", dpi=120)
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(iter_g_losses, color="blue", linewidth=0.5)
plt.title("Generator Loss (all iterations)"); plt.xlabel("Iteration"); plt.ylabel("Loss"); plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(iter_d_losses, color="orange", linewidth=0.5)
plt.title("Discriminator Loss (all iterations)"); plt.xlabel("Iteration"); plt.ylabel("Loss"); plt.grid(True)
plt.tight_layout()
plt.show()

# %%
test_metrics = evaluate(test_input, x_test)

print(f"Test set ({x_test.shape[0]} images)")
print(f"{'':10s}{'Degraded':>12s}{'Enhanced':>12s}")
print(f"{'MSE':10s}{test_metrics['mse_deg']:12.4f}{test_metrics['mse_enh']:12.4f}")
print(f"{'PSNR (dB)':10s}{test_metrics['psnr_deg']:12.2f}{test_metrics['psnr_enh']:12.2f}")
print(f"{'SSIM':10s}{test_metrics['ssim_deg']:12.4f}{test_metrics['ssim_enh']:12.4f}")

# %%
def error_map(img, ref):
    # Mean absolute error per pixel on the [0, 1] scale
    return np.mean(np.abs(to01(np.asarray(img)) - to01(np.asarray(ref))), axis=-1)

def show_images(original, degraded, enhanced, n=10):
    rows = [(degraded, "Degraded", False), (enhanced, "Enhanced", False), (original, "Original", False),
            (degraded, "|Degraded - Orig|", True), (enhanced, "|Enhanced - Orig|", True)]
    plt.figure(figsize=(15, 8.5))
    for i in range(n):
        for r, (imgs, title, is_err) in enumerate(rows):
            plt.subplot(len(rows), n, r * n + i + 1)
            if is_err:
                plt.imshow(error_map(imgs[i], original[i]), cmap="inferno", vmin=0, vmax=0.5)
            else:
                plt.imshow(np.clip(to01(np.asarray(imgs[i])), 0, 1))
            plt.title(title, fontsize=8)
            plt.axis("off")
    plt.tight_layout()
    plt.savefig("results/svhn_samples.png", dpi=120)
    plt.show()

generated = generator(test_input[:10], training=False)
show_images(x_test[:10], test_input[:10], generated)

# %%
# Same test images at different epochs: image row + error-map row per snapshot
keys = sorted(k for k in snapshots if k != "best") + ["best"]
rows = [("Degraded", np.asarray(sample_input))] + \
       [(f"Epoch {k}" if k != "best" else f"Best (ep {best_epoch})", snapshots[k]) for k in keys] + \
       [("Original", x_test[:N_SAMPLES])]

fig, axes = plt.subplots(len(rows), 2 * N_SAMPLES, figsize=(2 * N_SAMPLES * 1.1, len(rows) * 1.25))
for r, (label, imgs) in enumerate(rows):
    for i in range(N_SAMPLES):
        ax_img, ax_err = axes[r, 2 * i], axes[r, 2 * i + 1]
        ax_img.imshow(np.clip(to01(np.asarray(imgs[i])), 0, 1))
        ax_err.imshow(error_map(imgs[i], x_test[i]), cmap="inferno", vmin=0, vmax=0.5)
        ax_img.axis("off"); ax_err.axis("off")
    psnr = float(tf.reduce_mean(tf.image.psnr(to01(x_test[:N_SAMPLES]), to01(np.asarray(imgs, dtype="float32")), max_val=1.0)))
    axes[r, 0].text(-4, 16, f"{label}\n{psnr:.1f} dB", ha="right", va="center", fontsize=9)
plt.suptitle("Training progress on fixed test images (left: image, right: |error| vs original)")
plt.tight_layout()
plt.savefig("results/svhn_progress.png", dpi=120, bbox_inches="tight")
plt.show()


