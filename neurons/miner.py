# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): Set your name
# Copyright © 2023 <your name>

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import time
import typing
import bittensor as bt
from google import genai
# Bittensor Miner Template:
import template
import requests
import os



# import base miner class which takes care of most of the boilerplate
from template.base.miner import BaseMinerNeuron
from google.genai import types
from dotenv import load_dotenv


load_dotenv()



class Miner(BaseMinerNeuron):
    """
    Your miner neuron class. You should use this class to define your miner's behavior. In particular, you should replace the forward function with your own logic. You may also want to override the blacklist and priority functions according to your needs.

    This class inherits from the BaseMinerNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a miner such as blacklisting unrecognized hotkeys, prioritizing requests based on stake, and forwarding requests to the forward function. If you need to define custom
    """




    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        # TODO(developer): Anything specific to your use case you can do here
   

    def generate_prompt(self, path_to_image: str):

        # check if it's a URL
        if path_to_image.startswith("http://") or path_to_image.startswith("https://"):
            response = requests.get(path_to_image)
            response.raise_for_status()
            image_bytes = response.content
        else:
            with open(path_to_image, 'rb') as f:
                image_bytes = f.read()

        client = genai.Client(api_key=os.getenv("GEMENI_API"))

#         response = """Here's a detailed prompt describing the image:

# A square social media post or ad template with a clean, modern, and engaging design, promoting "Creative Social Media Marketing."

# The dominant background is a vibrant gradient blue, with subtle lighter areas in the center suggesting a cloud-like or ethereal effect.

# **Main Visuals & Text:**
# *   **Central Figure:** A smiling young woman with long brown hair, wearing round red-rimmed glasses and a light olive green collared shirt, is prominently featured on the right side. She is holding a dark gray smartphone with both hands, looking down at the screen with a cheerful expression.
# *   **Main Headline (Left Side):** Large, bold text arranged vertically. "Creative" and "Marketing" are in a flowing, light green/yellow script font. "Social" and "Media" are in a clean, bold, white sans-serif font, stacked between the script words. The overall headline reads "Creative Social Media Marketing."
# *   **Floating 3D Emojis/Icons:** Scattered across the blue background are various 3D social media-related graphics:
#     *   Top left: A red heart icon (like a "like" button).
#     *   Mid-right: A yellow emoji face with heart eyes.
#     *   Upper right: A blue thumbs-up icon (like a Facebook "like").
#     *   Far right: A red YouTube play button icon.
# *   **Logo Placeholder (Top Right):** A small yellow triangular play button icon followed by "LOGO" and "Tagline" in white text.

# **Service List (Mid-Left):**
# *   Below the main headline, there's a list of services in white, sans-serif text, each prefixed with a thin vertical white line:
#     *   | Page Platform Management
#     *   | Influencer Marketing
#     *   | Content Creation
#     *   | Content Marketing
#     *   | Community Management
#     *   | Consulting & Strategy
#     *   | Email Marketing

# **Quote (Bottom of Blue Section):**
# *   A white text box with a curved edge at the bottom contains the quote: "Connect Engage Succeed, Where Ideas Go Viral." in white sans-serif text.

# **Bottom White Banner Section:**
# *   This section features a clean white background with a subtle green border on the very left.
# *   **Left Side (Empowerment Message):** "Empowering Your" in black text, followed by "Online Presence" in larger, bold white text set against a rectangular lime green highlight.
# *   **Right Side (Contact Information):**
#     *   "Call for more:" in black text.
#     *   "www.yourwebsite.com" in black text.
#     *   "000 123 456 789" in bold black text (a placeholder phone number).
#     *   Various small icons: a colorful Instagram logo, a blue Facebook 'f' logo, a black and white speech bubble/call icon, and a black and white QR code.

# **Template Features (Very Bottom Green Banner):**
# *   A thin lime green strip at the very bottom displays small icons and text indicating template features: "Fully Editable," "Layer Organised," "Free Font Used," and "Easy Image Change."
# *   *Note: The text "IMAGE NOT INCLUDED" appears in a gray band at the very top of the overall template, indicating a placeholder.*

# The overall aesthetic is professional, friendly, and visually appealing, suitable for a digital marketing agency or social media specialist's promotional material."""

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type='image/jpeg',
                ),
                'Generate a detailed prompt describing the image above and remember to limit the description to 100 words only'
            ]
        )

        # print(f"Response Text: {response}")
        # return response
        print(f"Response Text: {response.text}")
        return response.text
        
    async def forward(
        self, synapse: template.protocol.ReversePrompt
    ) -> template.protocol.ReversePrompt:
        
        try:
            # print("Checkpoint 2 xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
            # print(f"Synapse :  {synapse}")
           
            # refined_prompt = await self.refine_prompt(synapse.prompt) 

            # synapse.output = refined_prompt
            
            generated_prompt = self.generate_prompt(synapse.path_to_image)
            synapse.output = generated_prompt
            print(f"Miner Output: {synapse.output}")
            return synapse
        
        except Exception as e:
            raise e

        
        return synapse

    async def blacklist(
        self, synapse: template.protocol.ReversePrompt
    ) -> typing.Tuple[bool, str]:
        """
        Determines whether an incoming request should be blacklisted and thus ignored. Your implementation should
        define the logic for blacklisting requests based on your needs and desired security parameters.

        Blacklist runs before the synapse data has been deserialized (i.e. before synapse.data is available).
        The synapse is instead contracted via the headers of the request. It is important to blacklist
        requests before they are deserialized to avoid wasting resources on requests that will be ignored.

        Args:
            synapse (template.protocol.Dummy): A synapse object constructed from the headers of the incoming request.

        Returns:
            Tuple[bool, str]: A tuple containing a boolean indicating whether the synapse's hotkey is blacklisted,
                            and a string providing the reason for the decision.

        This function is a security measure to prevent resource wastage on undesired requests. It should be enhanced
        to include checks against the metagraph for entity registration, validator status, and sufficient stake
        before deserialization of synapse data to minimize processing overhead.

        Example blacklist logic:
        - Reject if the hotkey is not a registered entity within the metagraph.
        - Consider blacklisting entities that are not validators or have insufficient stake.

        In practice it would be wise to blacklist requests from entities that are not validators, or do not have
        enough stake. This can be checked via metagraph.S and metagraph.validator_permit. You can always attain
        the uid of the sender via a metagraph.hotkeys.index( synapse.dendrite.hotkey ) call.

        Otherwise, allow the request to be processed further.
        """

        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return True, "Missing dendrite or hotkey"

        # TODO(developer): Define how miners should blacklist requests.
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        if (
            not self.config.blacklist.allow_non_registered
            and synapse.dendrite.hotkey not in self.metagraph.hotkeys
        ):
            # Ignore requests from un-registered entities.
            bt.logging.trace(
                f"Blacklisting un-registered hotkey {synapse.dendrite.hotkey}"
            )
            return True, "Unrecognized hotkey"

        if self.config.blacklist.force_validator_permit:
            # If the config is set to force validator permit, then we should only allow requests from validators.
            if not self.metagraph.validator_permit[uid]:
                bt.logging.warning(
                    f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Non-validator hotkey"

        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    async def priority(self, synapse: template.protocol.ReversePrompt) -> float:
        """
        The priority function determines the order in which requests are handled. More valuable or higher-priority
        requests are processed before others. You should design your own priority mechanism with care.

        This implementation assigns priority to incoming requests based on the calling entity's stake in the metagraph.

        Args:
            synapse (template.protocol.Dummy): The synapse object that contains metadata about the incoming request.

        Returns:
            float: A priority score derived from the stake of the calling entity.

        Miners may receive messages from multiple entities at once. This function determines which request should be
        processed first. Higher values indicate that the request should be processed first. Lower values indicate
        that the request should be processed later.

        Example priority logic:
        - A higher stake results in a higher priority value.
        """
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return 0.0

        # TODO(developer): Define how miners should prioritize requests.
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        priority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"Miner running... {time.time()}")
            time.sleep(5)
