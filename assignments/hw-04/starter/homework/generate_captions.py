from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, generate_qa_pairs


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    # 1. Ego car
    # {kart_name} is the ego car.

    # 2. Counting
    # There are {num_karts} karts in the scenario.

    # 3. Track name
    # The track is {track_name}.

    # 4. Relative position
    # {kart_name} is {position} of the ego car.

    captions = []
    for qa in generate_qa_pairs(info_path, view_index, img_width, img_height):
        q, a = qa["question"], qa["answer"]
        if q == "What kart is the ego car?":
            captions.append(f"{a} is the ego car.")
        elif q == "What track is this?":
            captions.append(f"The track is {a}.")
        elif q == "How many karts are there in the scenario?":
            captions.append(f"There are {a} karts in the scene.")
            captions.append(f"There are {a} karts in the scenario.")
        elif q.startswith("Is ") and "to the left or right" in q:
            name = q.split()[1]
            captions.append(f"{name} is to the {a} of the ego car.")
        elif q.startswith("Is ") and "in front of or behind" in q:
            name = q.split()[1]
            position = "in front of" if a == "front" else "behind"
            captions.append(f"{name} is {position} the ego car.")
        elif q.startswith("Where is "):
            name = q.split()[2]
            position = a.replace("front and", "in front of and").replace("behind and", "behind and")
            captions.append(f"{name} is {position} of the ego car.")
        elif q.startswith("How many karts are "):
            captions.append(f"There are {a} karts {q[len('How many karts are '):-1]}.")
    return list(dict.fromkeys(captions))


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    fire.Fire({"check": check_caption})


if __name__ == "__main__":
    main()
