import os
import sys
import glob
import random
from collections import Counter
import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def find_dataset_dir(dir_name="IIT_DB_selectie"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, dir_name),
        os.path.join(script_dir, "..", dir_name),
        os.path.join("Lab3", dir_name),
        dir_name
    ]
    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Folderul cu date '{dir_name}' nu a fost gasit in: {candidates}")

def load_dataset(base_dir):
    data = {"train": [], "test": []}
    classes = sorted([d for d in os.listdir(os.path.join(base_dir, "train")) if os.path.isdir(os.path.join(base_dir, "train", d))])
    
    for split in ["train", "test"]:
        split_dir = os.path.join(base_dir, split)
        for label in classes:
            class_dir = os.path.join(split_dir, label)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                    fpath = os.path.join(class_dir, fname)
                    data[split].append({
                        "path": fpath,
                        "filename": fname,
                        "label": label
                    })
    return data, classes

def extract_sift(gray, filename="", nfeatures=800):
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.04, edgeThreshold=10)
    kps, des = sift.detectAndCompute(gray, None)
    if len(kps) == 0:
        for ct, et in [(0.02, 20), (0.01, 30), (0.005, 50), (0.001, 100)]:
            sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=ct, edgeThreshold=et)
            kps, des = sift.detectAndCompute(gray, None)
            if len(kps) > 0:
                break
        if len(kps) == 0:
            print(f"SIFT nu a putut calcula niciun punct cheie pentru {filename} dupa ajustarea parametrilor.")
    return kps, des

def extract_orb(gray, filename="", nfeatures=1000):
    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=20)
    kps, des = orb.detectAndCompute(gray, None)
    if len(kps) == 0:
        for ft in [10, 5, 2, 0]:
            orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=ft)
            kps, des = orb.detectAndCompute(gray, None)
            if len(kps) > 0:
                break
        if len(kps) == 0:
            print(f"ORB nu a putut calcula niciun punct cheie pentru {filename} dupa ajustarea parametrilor.")
    return kps, des

def extract_fast_orb(gray, filename="", nfeatures=1000):
    fast = cv2.FastFeatureDetector_create(threshold=20)
    kps = fast.detect(gray, None)
    if len(kps) == 0:
        for th in [10, 5, 1]:
            fast = cv2.FastFeatureDetector_create(threshold=th)
            kps = fast.detect(gray, None)
            if len(kps) > 0:
                break
        if len(kps) == 0:
            print(f"FAST nu a putut calcula niciun punct cheie pentru {filename} dupa ajustarea parametrilor.")
            return [], None
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kps, des = orb.compute(gray, kps)
    return kps, des

def compute_features_for_split(image_entries, extract_func, method_name="SIFT", split="train"):
    results = []
    kp_counts = []
    zero_kp_count = 0
    
    for item in image_entries:
        img = cv2.imread(item["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Eroare la citirea imaginii: {item['path']}")
            continue
            
        kps, des = extract_func(img, filename=item["filename"])
        n_kps = len(kps)
        kp_counts.append(n_kps)
        
        if n_kps == 0 or des is None:
            zero_kp_count += 1
            if split == "train":
                print(f"Imaginea de train '{item['filename']}' nu are puncte cheie si este exclusa din setul de antrenare.")
                continue
            
        results.append({
            "path": item["path"],
            "filename": item["filename"],
            "label": item["label"],
            "keypoints": kps,
            "descriptors": des
        })
        
    return results, kp_counts, zero_kp_count

def run_exercise(dataset):
    methods = {
        "SIFT": extract_sift,
        "ORB": extract_orb,
        "FAST + ORB": extract_fast_orb
    }
    

    features_database = {}
    
    for method_name, method_func in methods.items():
        features_database[method_name] = {}
        
        for split in ["train", "test"]:
            features, counts, zeros = compute_features_for_split(
                dataset[split], method_func, method_name=method_name, split=split
            )
            features_database[method_name][split] = features
            
            total_kps = sum(counts)
            avg_kps = total_kps / len(counts) if counts else 0
            min_kps = min(counts) if counts else 0
            max_kps = max(counts) if counts else 0
            print(f"[{method_name} - {split:<5}] {len(counts)} imagini | Medie puncte: {avg_kps:.1f} | Min: {min_kps} | Max: {max_kps}")
            
    return features_database


def match_descriptors_bf(des_test, des_train, norm):
    if des_test is None or des_train is None or len(des_test) == 0 or len(des_train) == 0:
        return 0
    bf = cv2.BFMatcher(norm, crossCheck=True)
    matches = bf.match(des_test, des_train)
    return len(matches)

def match_descriptors_knn(des_test, des_train, norm, ratio=0.75):
    if des_test is None or des_train is None or len(des_test) < 2 or len(des_train) < 2:
        return 0
    bf = cv2.BFMatcher(norm, crossCheck=False)
    matches_raw = bf.knnMatch(des_test, des_train, k=2)
    count = 0
    for pair in matches_raw:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            count += 1
    return count

def match_test_with_train(test_features, train_features, norm, procedure="BF"):
    matching_results = []
    total_test = len(test_features)
    total_train = len(train_features)
    
    for idx, test_item in enumerate(test_features):
        des_test = test_item["descriptors"]
        train_matches = []
        
        for tr_item in train_features:
            des_tr = tr_item["descriptors"]
            if procedure == "BF":
                count = match_descriptors_bf(des_test, des_tr, norm)
            else:
                count = match_descriptors_knn(des_test, des_tr, norm, ratio=0.75)
                
            train_matches.append({
                "filename": tr_item["filename"],
                "label": tr_item["label"],
                "match_count": count
            })
            
        matching_results.append({
            "test_filename": test_item["filename"],
            "true_label": test_item["label"],
            "train_matches": train_matches
        })
        
        if (idx + 1) % 20 == 0 or (idx + 1) == total_test:
            print(f"  [{procedure}] Progres: {idx + 1}/{total_test} imagini test potrivite.")
            
    return matching_results

def run_exercise_2b(features_database, method_name="SIFT"):
    train_features = features_database[method_name]["train"]
    test_features = features_database[method_name]["test"]
    norm = cv2.NORM_L2 if method_name == "SIFT" else cv2.NORM_HAMMING
    
    bf_results = match_test_with_train(test_features, train_features, norm, procedure="BF")
    
    knn_results = match_test_with_train(test_features, train_features, norm, procedure="kNN")
    
    return {"BF": bf_results, "kNN": knn_results}

def compute_best_matches(matching_results):
    best_matches_per_test = []
    
    for item in matching_results:
        train_matches = item["train_matches"]
        max_matches = max(m["match_count"] for m in train_matches)
        
        best_images = [m for m in train_matches if m["match_count"] == max_matches]
        
        best_matches_per_test.append({
            "test_filename": item["test_filename"],
            "true_label": item["true_label"],
            "max_matches": max_matches,
            "best_images": best_images
        })
        
    return best_matches_per_test

def run_exercise_2c(matching_results_dict):
    
    best_matches_dict = {}
    
    for proc_name, results in matching_results_dict.items():
        best_matches = compute_best_matches(results)
        best_matches_dict[proc_name] = best_matches
        
        single_best = sum(1 for item in best_matches if len(item["best_images"]) == 1)
        multiple_best = sum(1 for item in best_matches if len(item["best_images"]) > 1)
        
        for item in best_matches[:5]:
            matched_files = [m["filename"] + f" ({m['label']})" for m in item["best_images"]]
            print(f"  * {item['test_filename']} ({item['true_label']}) -> Max: {item['max_matches']} potriviri | Set train: {matched_files}")
    return best_matches_dict

def assign_labels_by_voting(best_matches_list):
    predictions = []
    parity_cases = []
    
    for item in best_matches_list:
        test_file = item["test_filename"]
        true_label = item["true_label"]
        best_images = item["best_images"]
        if item["max_matches"] == 0 or len(best_images) == 0:
            predicted_label = random.choice(["BCU", "BVD_COPOU", "UAIC"])
            print(f"Imaginea de test '{test_file}' nu are puncte cheie/potriviri -> S-a atribuit aleator: {predicted_label}")
            is_parity = True
        elif len(best_images) == 1:
            predicted_label = best_images[0]["label"]
            is_parity = False
        else:
            votes = Counter(img["label"] for img in best_images)
            max_votes = max(votes.values())
            top_labels = [label for label, count in votes.items() if count == max_votes]
            
            if len(top_labels) == 1:
                predicted_label = top_labels[0]
                is_parity = False
            else:
                is_parity = True
                parity_cases.append((test_file, top_labels))
                predicted_label = random.choice(top_labels)
                print(f"Imaginea: {test_file:<15} | Egalitate intre etichetele: {top_labels} -> S-a atribuit aleator: {predicted_label}")
                
        predictions.append({
            "test_filename": test_file,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "is_parity": is_parity
        })
        
    return predictions, parity_cases

def run_exercise_2d(best_matches_dict):
    all_predictions = {}
    for proc_name, best_matches in best_matches_dict.items():
        predictions, parities = assign_labels_by_voting(best_matches)
        all_predictions[proc_name] = predictions
        print(f"Total cazuri de paritate ({proc_name}): {len(parities)}")
    return all_predictions



def compute_accuracy_and_confusion_matrix(predictions, classes):
    correct = 0
    total = len(predictions)
    conf_matrix = {t: {p: 0 for p in classes} for t in classes}
    
    for item in predictions:
        true_label = item["true_label"]
        pred_label = item["predicted_label"]
        conf_matrix[true_label][pred_label] += 1
        if pred_label == true_label:
            correct += 1
            
    accuracy = (correct / total) * 100 if total > 0 else 0
    return accuracy, correct, total, conf_matrix

def run_exercise_2e(predictions_dict, classes):
    
    for proc_name, predictions in predictions_dict.items():
        acc, corr, tot, conf_mat = compute_accuracy_and_confusion_matrix(predictions, classes)
        
        title_col = "Real / Prezis"
        header = f"{title_col:<14} | " + " | ".join(f"{c:<10}" for c in classes)
        print(header)
        print("-" * len(header))
        for true_cls in classes:
            row_str = f"{true_cls:<14} | " + " | ".join(f"{conf_mat[true_cls][pred_cls]:<10}" for pred_cls in classes)
            print(row_str)
            

def main():
    base_dir = find_dataset_dir("IIT_DB_selectie")
    dataset, classes = load_dataset(base_dir)
    
    features_database = run_exercise(dataset)
    matching_results = run_exercise_2b(features_database, method_name="SIFT")
    best_matches_dict = run_exercise_2c(matching_results)
    predictions_dict = run_exercise_2d(best_matches_dict)
    run_exercise_2e(predictions_dict, classes)

if __name__ == "__main__":
    main()
