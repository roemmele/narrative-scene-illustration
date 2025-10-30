import os
import commentjson
import base64
import httpx
import logging
from PIL import Image
from io import BytesIO
import requests

logger = logging.getLogger(__name__)


def load_json(filepath):
    assert os.path.exists(filepath), "{} not found".format(filepath)
    with open(filepath) as f:
        obj = commentjson.load(f)
    return obj


def filter_items(items, select_subset):
    filtered_items = []
    for item in items:
        if all(item[key] == select_subset[key] for key in select_subset):
            filtered_items.append(item)
    return filtered_items


def encode_image_from_url(url, resize_to=None):
    image_obj = httpx.get(url).content
    image_format = get_image_format(url)
    if resize_to:
        image_obj = resize_image_obj(image_obj=image_obj,
                                     image_format=image_format,
                                     new_width=resize_to[0] if resize_to else None,
                                     new_height=resize_to[1] if resize_to else None)
    encoded_image = base64.b64encode(image_obj).decode("utf-8")
    return encoded_image


def encode_image_from_file(filepath, resize_to=None):
    with open(filepath, "rb") as f:
        image_obj = f.read()
    image_format = get_image_format(filepath)
    if resize_to:
        image_obj = resize_image_obj(image_obj=image_obj,
                                     image_format=image_format,
                                     new_width=resize_to[0] if resize_to else None,
                                     new_height=resize_to[1] if resize_to else None)
    encoded_image = base64.b64encode(image_obj).decode("utf-8")
    return encoded_image


def get_image_format(path):
    extension = path.split(".")[-1]
    if extension == "png":
        return "png"
    elif extension == "jpg" or extension == "jpeg":
        return "jpeg"
    elif extension == "gif":
        return "gif"
    elif extension == "webp":
        return "webp"
    else:
        assert False, "unrecognized file extension: {}".format(path)


def get_media_type(path):
    if path.endswith(".png"):
        return "image/png"
    elif path.endswith(".jpg") or path.endswith(".jpeg"):
        return "image/jpeg"
    elif path.endswith(".gif"):
        return "image/gif"
    elif path.endswith(".webp"):
        return "image/webp"
    else:
        assert False, "unrecognized media type: {}".format(path)


def resize_image_obj(image_obj, image_format, new_width=None, new_height=None):
    assert new_width or new_height, "must specify either new_width or new_height"
    image = Image.open(BytesIO(image_obj))
    # If only height or only width is specified, automatically calculate the other dimension to maintain aspect ratio
    if not new_height:
        new_height = int(image.height * (new_width / image.width))
    elif not new_width:
        new_width = int(image.width * (new_height / image.height))
    image = image.resize((new_width, new_height), Image.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    image_obj = buffer.getvalue()
    logger.info("Resized image to {}x{}".format(new_width, new_height))
    return image_obj


def create_html_display_for_image_file(filepath, image_width=500):
    value = ("data:image/{};base64,{}".format(filepath.split(".")[-1], encode_image_from_file(filepath))
             if not filepath.startswith("http") else filepath)
    value = '<img src="{}" style="width:{}px"/>'.format(value, image_width)
    return value


def combine_images(image1_path, image2_path, output_path=None):
    """
    Combine two images horizontally (side by side)

    Args:
        image1_path (str): Path or URL to the first image
        image2_path (str): Path or URL to the second image 
        output_path (str): Path to save the combined image (optional)

    Returns:
        PIL.Image: Combined image object
    """
    # Open the images, handling both local paths and URLs
    if image1_path.startswith('http'):
        response = requests.get(image1_path)
        img1 = Image.open(BytesIO(response.content))
    else:
        img1 = Image.open(image1_path)

    if image2_path.startswith('http'):
        response = requests.get(image2_path)
        img2 = Image.open(BytesIO(response.content))
    else:
        img2 = Image.open(image2_path)

    # Resize images to have the same height (optional)
    min_height = min(img1.height, img2.height)
    img1 = img1.resize(
        (int(img1.width * min_height / img1.height), min_height))
    img2 = img2.resize(
        (int(img2.width * min_height / img2.height), min_height))

    # Create a new image with combined width
    combined_width = img1.width + img2.width
    combined_image = Image.new('RGB', (combined_width, min_height))

    # Paste the images
    combined_image.paste(img1, (0, 0))
    combined_image.paste(img2, (img1.width, 0))

    # Save if output path is provided
    if output_path:
        combined_image.save(output_path)
        print("Saved combined image to {}".format(output_path))

    return combined_image
