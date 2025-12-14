# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): Set your name
# Copyright © 2023 <your name>

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import typing
import bittensor as bt
import time
from pydantic import Field

# Protocol definitions for image-to-prompt and prompt optimization operations

class ReversePrompt(bt.Synapse):
    """
    Protocol for reverse prompt operation (image to prompt generation).
    
    Attributes:
    - path_to_image: Path to the image file
    - output: Generated prompt from the image
    """
    path_to_image: str
    output: typing.Optional[str] = None
    
    def deserialize(self) -> str:
        return self.output


class OptimizePrompt(bt.Synapse):
    """
    Synapse for prompt optimization.
    Accepts both string and list for sample_user_query.
    Output can be string or dict depending on miner response.
    """
    system_prompt: str = ""
    json_schema: dict = Field(default_factory=dict)

    # Accept string OR list
    sample_user_query: typing.Union[str, typing.List[str], None] = None

    # Allow miner to send dict OR string
    output: typing.Optional[typing.Union[str, dict]] = None

    timestamp: float = Field(default_factory=time.time)

    def deserialize(self):
        # Always return raw output to the validator
        return self.output