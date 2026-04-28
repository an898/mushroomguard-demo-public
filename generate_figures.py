import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import random

from predict import predict_image


def get_random_image(folder):
    files = list(Path(folder).glob("*"))
    return str(random.choice(files))


def find_misclassified(folder, true_label, max_tries=50):
    files = list(Path(folder).glob("*"))

    for _ in range(max_tries):
        img_path = str(random.choice(files))
        pred, conf = predict_image(img_path)

        if pred != true_label:
            return img_path, pred, conf

    return None, None, None


def save_figure(img_path, true_label, title_name):
    pred, conf = predict_image(img_path)
    img = Image.open(img_path)

    plt.figure()
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"{title_name}\nTrue: {true_label} | Pred: {pred} | Conf: {conf:.2%}")
    plt.savefig(f"{title_name}.png", bbox_inches='tight')
    plt.close()

    print(f"Saved {title_name}.png")


def main():
    # 1. Correct edible
    edible_img = get_random_image("data/test/edible")
    save_figure(edible_img, "edible", "figure_1_correct_edible")

    # 2. Correct poisonous
    poisonous_img = get_random_image("data/test/poisonous")
    save_figure(poisonous_img, "poisonous", "figure_2_correct_poisonous")

    # 3. Misclassified (VERY IMPORTANT)
    wrong_img, pred, conf = find_misclassified("data/test/poisonous", "poisonous")

    if wrong_img:
        save_figure(wrong_img, "poisonous", "figure_3_incorrect")
    else:
        print("⚠️ Could not find misclassified example (try again)")

    # 4. Low confidence example
    # (just random — you’ll pick the one with lowest confidence manually if needed)
    uncertain_img = get_random_image("data/test/edible")
    save_figure(uncertain_img, "edible", "figure_4_uncertain")


if __name__ == "__main__":
    main()