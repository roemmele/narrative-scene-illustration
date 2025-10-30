import os
import sys
import fire
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.utils import get_image_format, resize_image_obj
from PIL import Image


def resize_image(image_path, output_path, new_width=None, new_height=None):
    with open(image_path, "rb") as f:
        image_obj = f.read()
    image_format = get_image_format(image_path)
    try:
        image_obj = resize_image_obj(image_obj=image_obj,
                                     image_format=image_format,
                                     new_width=new_width,
                                     new_height=new_height)
    except Exception as e:
        print("Error resizing image '{}': {}".format(image_path, e))
        return
    with open(output_path, "wb") as f:
        f.write(image_obj)


def main(input_folder, output_folder, new_width=None, new_height=None):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    n_images = 0
    for filename in tqdm(os.listdir(input_folder), desc="Resizing images"):
        if not os.path.isdir(filename):
            resize_image(os.path.join(input_folder, filename),
                         os.path.join(output_folder, filename),
                         new_width=new_width,
                         new_height=new_height)
            n_images += 1
    print("Saved {} resized images to {}".format(n_images, output_folder))


if __name__ == "__main__":
    fire.Fire(main)
