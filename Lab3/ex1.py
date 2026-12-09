import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def find_image_path(filename="palatulculturii.webp"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, filename),
        os.path.join(script_dir, "..", filename),
        os.path.join(script_dir, "..", "..", "Lab3", filename),
        os.path.join("Lab3", filename),
        filename
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Imaginea '{filename}' nu a fost gasita in caile verificate: {candidates}")

def detect_sift(gray):
    sift = cv2.SIFT_create(contrastThreshold=0.04, edgeThreshold=10)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if len(keypoints) == 0:
        for ct, et in [(0.02, 20), (0.01, 30), (0.005, 50), (0.001, 100)]:
            sift = cv2.SIFT_create(contrastThreshold=ct, edgeThreshold=et)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            if len(keypoints) > 0:
                break
        if len(keypoints) == 0:
            print("SIFT nu a putut calcula niciun punct cheie dupa ajustarea parametrilor.")
    return keypoints, descriptors

def detect_orb(gray, nfeatures=3000):
    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=20)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if len(keypoints) == 0:
        for ft in [10, 5, 2, 0]:
            orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=ft)
            keypoints, descriptors = orb.detectAndCompute(gray, None)
            if len(keypoints) > 0:
                break
        if len(keypoints) == 0:
            print("ORB nu a putut calcula niciun punct cheie dupa ajustarea parametrilor.")
    return keypoints, descriptors

def detect_harris(gray, threshold_ratio=0.01, k=0.04):
    gray_f = np.float32(gray)
    dst = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=k)
    dst_dilated = cv2.dilate(dst, None)
    is_local_max = (dst == dst_dilated)
    
    thresholds = [threshold_ratio, 0.005, 0.001, 0.0001]
    corners = np.array([])
    for tr in thresholds:
        corners = np.argwhere((dst > tr * dst.max()) & is_local_max)
        if len(corners) > 0:
            break
            
    if len(corners) == 0:
        print("Harris Corner nu a putut calcula niciun punct cheie dupa ajustarea parametrilor.")
        return [], None
        
    keypoints = [
        cv2.KeyPoint(x=float(c[1]), y=float(c[0]), size=3.0, response=float(dst[c[0], c[1]]))
        for c in corners
    ]
    return keypoints, None

def detect_fast(gray, threshold=25):
    thresholds = [threshold, 15, 10, 5, 1]
    keypoints = []
    for th in thresholds:
        fast = cv2.FastFeatureDetector_create(threshold=th, nonmaxSuppression=True)
        keypoints = fast.detect(gray, None)
        if len(keypoints) > 0:
            break
            
    if len(keypoints) == 0:
        print("FAST nu a putut calcula niciun punct cheie dupa ajustarea parametrilor.")
        return [], None
    return keypoints, None


def plot_keypoints_comparison(image, methods_dict):
    n_methods = len(methods_dict)
    cols = 2
    rows = (n_methods + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6 * rows))
    fig.canvas.manager.set_window_title("1.a - Detectie puncte cheie")
    fig.suptitle("-", fontsize=16, fontweight='bold')
    axes = np.array(axes).reshape(-1)
    
    for idx, (name, (kps, _)) in enumerate(methods_dict.items()):
        flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if name in ["SIFT", "ORB"] else cv2.DRAW_MATCHES_FLAGS_DEFAULT
        img_with_kp = cv2.drawKeypoints(image, kps, None, color=(0, 255, 0), flags=flags)
        img_rgb = cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB)
        
        axes[idx].imshow(img_rgb)
        axes[idx].set_title(f"{name} ({len(kps)} puncte cheie detectate)", fontsize=13, fontweight='bold')
        axes[idx].axis("off")
        
    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")
        
    plt.tight_layout()
    plt.show()

def compute_grid_distribution(keypoints, image_shape, grid_size=(8, 8)):
    H, W = image_shape[:2]
    rows, cols = grid_size
    h_step = H / rows
    w_step = W / cols
    
    grid_counts = np.zeros(grid_size, dtype=int)
    for kp in keypoints:
        x, y = kp.pt
        r = int(min(max(y // h_step, 0), rows - 1))
        c = int(min(max(x // w_step, 0), cols - 1))
        grid_counts[r, c] += 1
        
    return grid_counts

def plot_grid_distributions(image, methods_dict, grid_size=(8, 8)):
    n_methods = len(methods_dict)
    cols = 2
    rows = (n_methods + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(14, 6 * rows))
    fig.canvas.manager.set_window_title("1.b - Distributie spatiala 8x8")
    fig.suptitle("1.b - Distributie spatiala puncte cheie pe grila 8x8", fontsize=8, fontweight='bold')
    axes = np.array(axes).reshape(-1)
    
    for idx, (name, (kps, _)) in enumerate(methods_dict.items()):
        grid_counts = compute_grid_distribution(kps, image.shape, grid_size)
        
        im = axes[idx].imshow(grid_counts, cmap="YlOrRd", interpolation="nearest")
        axes[idx].set_title(f"{name} (Total: {len(kps)})", fontsize=10, fontweight='bold')
        
        max_val = grid_counts.max() if grid_counts.max() > 0 else 1
        for r in range(grid_size[0]):
            for c in range(grid_size[1]):
                val = grid_counts[r, c]
                text_color = "white" if val > 0.55 * max_val else "black"
                axes[idx].text(c, r, str(val), ha="center", va="center", color=text_color, fontsize=8, fontweight='bold')
                
        fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        
    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")
        
    plt.tight_layout()
    plt.show()

def match_bf(des1, des2, norm=cv2.NORM_L2):
    if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
        return []
    bf = cv2.BFMatcher(norm, crossCheck=True)
    matches = bf.match(des1, des2)
    return sorted(matches, key=lambda m: m.distance)

def match_knn(des1, des2, ratio=0.75, norm=cv2.NORM_L2):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    bf = cv2.BFMatcher(norm, crossCheck=False)
    matches_raw = bf.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in matches_raw:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good_matches.append(pair[0])
    return sorted(good_matches, key=lambda m: m.distance)

def evaluate_blur(gray):
    kp_orig, des_orig = detect_sift(gray)
    
    blur_configs = [
        ("Mean 3x3", cv2.blur(gray, (3, 3))),
        ("Mean 7x7", cv2.blur(gray, (7, 7))),
        ("Mean 13x13", cv2.blur(gray, (13, 13))),
        ("Gaussian 3x3", cv2.GaussianBlur(gray, (3, 3), 0)),
        ("Gaussian 7x7", cv2.GaussianBlur(gray, (7, 7), 0)),
        ("Gaussian 13x13", cv2.GaussianBlur(gray, (13, 13), 0))
    ]
    
    names = []
    kp_counts = []
    bf_counts = []
    knn_counts = []
    
    sample_blur_img = None
    sample_blur_kps = None
    sample_blur_matches = None
    
    for name, blurred in blur_configs:
        kp_b, des_b = detect_sift(blurred)
        matches_bf = match_bf(des_orig, des_b)
        matches_knn = match_knn(des_orig, des_b, ratio=0.75)
        
        names.append(name)
        kp_counts.append(len(kp_b))
        bf_counts.append(len(matches_bf))
        knn_counts.append(len(matches_knn))
        
        if name == "Gaussian 7x7":
            sample_blur_img = blurred
            sample_blur_kps = kp_b
            sample_blur_matches = matches_knn[:40]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.canvas.manager.set_window_title("1.c - Robustete la blurare")
    
    x = np.arange(len(names))
    width = 0.35
    rects1 = ax1.bar(x - width/2, bf_counts, width, label='Brute Force', color='#3498db')
    rects2 = ax1.bar(x + width/2, knn_counts, width, label='kNN (Lowe ratio = 0.75)', color='#2ecc71')
    
    ax1.set_title("1.c - Numarul de potriviri in functie de gradul de blurare", fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_ylabel("Numar de potriviri", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    for r in rects1:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for r in rects2:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
                     
    if sample_blur_img is not None and sample_blur_matches:
        match_vis = cv2.drawMatches(
            gray, kp_orig,
            sample_blur_img, sample_blur_kps,
            sample_blur_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        ax2.imshow(match_vis, cmap='gray')
        ax2.set_title("Exemplu potriviri kNN (Original vs Gaussian 7x7 - primele 40 potriviri)", fontsize=11, fontweight='bold')
        ax2.axis('off')
        
    plt.tight_layout()
    plt.show()

def evaluate_rotation(gray):
    kp_orig, des_orig = detect_sift(gray)
    H, W = gray.shape[:2]
    center = (W / 2, H / 2)
    
    angles = [15, 30, 45, 90, 135, 180]
    names = [f"{a}°" for a in angles]
    kp_counts = []
    bf_counts = []
    knn_counts = []
    
    sample_rot_img = None
    sample_rot_kps = None
    sample_rot_matches = None
    
    for angle in angles:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (W, H))
        
        kp_r, des_r = detect_sift(rotated)
        matches_bf = match_bf(des_orig, des_r)
        matches_knn = match_knn(des_orig, des_r, ratio=0.75)
        
        kp_counts.append(len(kp_r))
        bf_counts.append(len(matches_bf))
        knn_counts.append(len(matches_knn))
        
        if angle == 45:
            sample_rot_img = rotated
            sample_rot_kps = kp_r
            sample_rot_matches = matches_knn[:40]
            
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.canvas.manager.set_window_title("1.d - Robustete la rotatie")
    
    x = np.arange(len(names))
    width = 0.35
    rects1 = ax1.bar(x - width/2, bf_counts, width, label='Brute Force', color='#9b59b6')
    rects2 = ax1.bar(x + width/2, knn_counts, width, label='kNN (Lowe ratio = 0.75)', color='#e67e22')
    
    ax1.set_title("1.d - Numarul de potriviri in functie de unghiul de rotatie", fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_ylabel("Numar de potriviri", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    for r in rects1:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for r in rects2:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
                     
    if sample_rot_img is not None and sample_rot_matches:
        match_vis = cv2.drawMatches(
            gray, kp_orig,
            sample_rot_img, sample_rot_kps,
            sample_rot_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        ax2.imshow(match_vis, cmap='gray')
        ax2.set_title("Exemplu potriviri kNN (Original vs Rotatie 45° - primele 40 potriviri)", fontsize=11, fontweight='bold')
        ax2.axis('off')
        
    plt.tight_layout()
    plt.show()

def add_gaussian_noise(image, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, image.shape)
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy

def evaluate_noise(gray):
    kp_orig, des_orig = detect_sift(gray)
    
    sigmas = [5, 15, 25, 50, 75, 100]
    names = [f"σ={s}" for s in sigmas]
    kp_counts = []
    bf_counts = []
    knn_counts = []
    
    sample_noise_img = None
    sample_noise_kps = None
    sample_noise_matches = None
    
    for sigma in sigmas:
        noisy = add_gaussian_noise(gray, mean=0, sigma=sigma)
        
        kp_n, des_n = detect_sift(noisy)
        matches_bf = match_bf(des_orig, des_n)
        matches_knn = match_knn(des_orig, des_n, ratio=0.75)
        
        kp_counts.append(len(kp_n))
        bf_counts.append(len(matches_bf))
        knn_counts.append(len(matches_knn))
        
        if sigma == 25:
            sample_noise_img = noisy
            sample_noise_kps = kp_n
            sample_noise_matches = matches_knn[:40]
            
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.canvas.manager.set_window_title("1.e - Robustete la zgomot Gaussian")
    
    x = np.arange(len(names))
    width = 0.35
    rects1 = ax1.bar(x - width/2, bf_counts, width, label='Brute Force', color='#e74c3c')
    rects2 = ax1.bar(x + width/2, knn_counts, width, label='kNN (Lowe ratio = 0.75)', color='#1abc9c')
    
    ax1.set_title("1.e - Numarul de potriviri in functie de deviatia standard (sigma)", fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_ylabel("Numar de potriviri", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    for r in rects1:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for r in rects2:
        h = r.get_height()
        ax1.annotate(f'{h}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9)
                     
    if sample_noise_img is not None and sample_noise_matches:
        match_vis = cv2.drawMatches(
            gray, kp_orig,
            sample_noise_img, sample_noise_kps,
            sample_noise_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        ax2.imshow(match_vis, cmap='gray')
        ax2.set_title("Exemplu potriviri kNN (Original vs Zgomot Gaussian σ=25 - primele 40 potriviri)", fontsize=11, fontweight='bold')
        ax2.axis('off')
        
    plt.tight_layout()
    plt.show()


def main():
    img_path = find_image_path("palatulculturii.webp")
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"Nu s-a putut incarca imaginea de la calea: {img_path}")
        
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    kp_sift, des_sift = detect_sift(gray)
    kp_orb, des_orb = detect_orb(gray, nfeatures=3000)
    kp_harris, des_harris = detect_harris(gray, threshold_ratio=0.01)
    kp_fast, des_fast = detect_fast(gray, threshold=25)
    
    methods = {
        "SIFT": (kp_sift, des_sift),
        "ORB": (kp_orb, des_orb),
        "Harris Corner": (kp_harris, des_harris),
        "FAST": (kp_fast, des_fast)
    }
    
    plot_keypoints_comparison(image, methods)
    plot_grid_distributions(image, methods, grid_size=(8, 8))
    evaluate_blur(gray)
    evaluate_rotation(gray)
    evaluate_noise(gray)

if __name__ == "__main__":
    main()
