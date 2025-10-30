import time
import requests
import tqdm
import replicate
import logging

logger = logging.getLogger(__name__)


def generate_images_on_replicate(prompt,
                                 api_key,
                                 model,
                                 parameters={},
                                 max_attempts=3,
                                 wait_secs=2):
    for attempt_i in range(max_attempts):
        client = replicate.client.Client(api_token=api_key)
        try:
            output = client.run(model, input={"prompt": prompt, **parameters})
            if not output:
                raise
            if type(output) != str:
                output = output.url
            logging.info("Completed image generation")
            return output
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            if "NSFW" in str(e):  # Prompt was blocked, don't bother re-trying
                break
            time.sleep(wait_secs)

    logging.info("Job failure")
    return None
