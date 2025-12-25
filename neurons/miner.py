import time
import typing
import bittensor as bt
from google import genai
import template
import requests
import os
from pathlib import Path
from template.base.miner import BaseMinerNeuron
from google.genai import types
from dotenv import load_dotenv
import json
from template.protocol import OptimizePrompt

load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  


class Miner(BaseMinerNeuron):

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        
        api_key = GEMINI_API_KEY 
        if api_key:
            bt.logging.info(f"✓ GEMINI_API key loaded successfully (length: {len(api_key)})")
        else:
            bt.logging.error("✗ GEMINI_API key not found!")
        
        bt.logging.info("✓ Miner initialized successfully.")
        
    def connect_to_gemini(self, image_bytes: bytes = None, operation: str = "optimize_prompt", 
                      system_prompt: str = None, sample_query: str = None, json_schema: dict = None):
        api_key = GEMINI_API_KEY 
    
        if not api_key:
            bt.logging.error("✗ Missing GEMINI_API key in environment.")
            raise ValueError("Missing GEMINI_API key in .env file")

        bt.logging.debug("Initializing Gemini client...")
        client = genai.Client(api_key=api_key)

        if operation == "optimize_prompt":
            bt.logging.info("→ Sending system prompt optimization request to model...")
        
            # Validate required parameters
            if not system_prompt or not sample_query or not json_schema:
                raise ValueError("system_prompt, sample_query, and json_schema are required for optimize_prompt operation")
        
            # Create generation config
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=json_schema,
                temperature=0.7
            )
        
            # Build the prompt - ask Gemini to optimize the system prompt
            optimization_task = f"""Analyze and optimize the following system prompt for better performance and clarity.

Original System Prompt:
{system_prompt}

Sample User Query (for context):
{sample_query}

Your task is to:
1. Improve the clarity and specificity of instructions
2. Enhance structure and logical flow
3. Add concrete examples if missing
4. Remove ambiguities and contradictions
5. Ensure comprehensive coverage of the task

Provide the optimized system prompt as JSON output."""
        
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=optimization_task,
                    config=config
                )
            
                bt.logging.info(f"✓ System prompt optimization request successful.")
                return response
            
            except Exception as e:
                bt.logging.error(f"✗ Gemini API error during optimization: {e}")
                raise
    
        else:  
            if not image_bytes:
                raise ValueError("image_bytes is required for image prompt generation")
            
            bt.logging.info("→ Sending image to Gemini model for prompt generation...")
        
            try:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
                        'Generate a detailed prompt describing the image above and remember to limit the description to 100 words only'
                    ]
                )
                bt.logging.info("✓ Prompt generated successfully from image.")
                return response
            
            except Exception as e:
                bt.logging.error(f"✗ Gemini API error during image processing: {e}")
                raise
            
    def generate_prompt(self, path_to_image: str):
        try:
            bt.logging.info(f"→ Starting prompt generation")

            # Fetch image
            if path_to_image.startswith("http://") or path_to_image.startswith("https://"):
                bt.logging.debug("Fetching image from URL...")
                response = requests.get(path_to_image)
                response.raise_for_status()
                image_bytes = response.content
                response = self.connect_to_gemini(image_bytes=image_bytes)
                
            else:
                bt.logging.debug("Reading image from local path...")
                with open(path_to_image, 'rb') as f:
                    image_bytes = f.read()
                response = self.connect_to_gemini(image_bytes=image_bytes)
                bt.logging.info("✓ Image loaded from local file.")
               
            bt.logging.debug(f"Model Response: {response.text[:200]}...")  
            return response.text

        except requests.exceptions.RequestException as re:
            bt.logging.error(f"✗ Network error while fetching image: {re}")
            raise
        except Exception as e:
            bt.logging.error(f"✗ Error during prompt generation: {e}", exc_info=True)
            raise
        
    async def optimize_prompt(self, system_prompt: str, sample_user_query: typing.Union[str, list], json_schema: dict) -> dict:
        """
        Optimize system prompt using Gemini and always return a dict.
        """
        try:
            bt.logging.info(f"Starting System Prompt Optimization...")
            
            # Handle both string and list inputs for sample_user_query
            if isinstance(sample_user_query, list):
                bt.logging.info(f"Received list of {len(sample_user_query)} queries, joining them...")
                sample_user_query = "\n".join(sample_user_query)
            
            bt.logging.debug(f"Original system prompt: {system_prompt[:100]}...")
            bt.logging.debug(f"Sample query (for context): {sample_user_query[:100]}...")
            
            response = self.connect_to_gemini(
                operation="optimize_prompt",
                system_prompt=system_prompt,
                sample_query=sample_user_query,
                json_schema=json_schema
            )
            
            bt.logging.info(f"Raw Gemini response length: {len(response.text)}")
            bt.logging.debug(f"Response preview: {response.text[:300]}...") 
            
            try:
                optimized_data = json.loads(response.text)
                
                # Validate it's a dict
                if not isinstance(optimized_data, dict):
                    bt.logging.error(f"Gemini returned non-dict type: {type(optimized_data)}")
                    return {}
                
                bt.logging.info("✓ Successfully parsed optimized prompt JSON")
                bt.logging.info(f"Parsed keys: {list(optimized_data.keys())}")
                return optimized_data
            
            except json.JSONDecodeError as e:
                bt.logging.error(f"✗ Failed to parse JSON response: {e}")
                bt.logging.error(f"Raw response: {response.text}")
                return {}
        
        except Exception as e:
            bt.logging.error(f"✗ Error during system prompt optimization: {e}", exc_info=True)
            return {}
        
        
 
    async def forward(
        self, synapse: OptimizePrompt
    ) -> OptimizePrompt:
        """Primary forward handler for OptimizePrompt"""
        bt.logging.info("=" * 60)
        bt.logging.info("✓ Forward function triggered for OptimizePrompt.")
        bt.logging.info("=" * 60)
        
        try:
            # Validate synapse
            bt.logging.info(f"Received synapse:")
            bt.logging.info(f"  - Type: {type(synapse).__name__}")
            bt.logging.info(f"  - Has 'output' attr: {hasattr(synapse, 'output')}")
            bt.logging.info(f"  - Initial output value: {synapse.output}")
            bt.logging.info(f"  - System prompt : {synapse.system_prompt[:100]}...")
            bt.logging.info(f"  - Sample query type: {type(synapse.sample_user_query)}")
            
            # Call optimize_prompt - optimizes the SYSTEM PROMPT
            optimized_result = await self.optimize_prompt(
                system_prompt=synapse.system_prompt,
                sample_user_query=synapse.sample_user_query,
                json_schema=synapse.json_schema
            )
            
            # Validate result
            bt.logging.info(f"System prompt optimization result:")
            bt.logging.info(f"  - Type: {type(optimized_result)}")
            bt.logging.info(f"  - Is dict: {isinstance(optimized_result, dict)}")
            bt.logging.info(f"  - Content: {optimized_result}")
            
            # Set output on synapse
            synapse.output = optimized_result
            
            # Verify it was set
            bt.logging.info(f"After setting output:")
            bt.logging.info(f"  - Has 'output' attr: {hasattr(synapse, 'output')}")
            bt.logging.info(f"  - Output value: {synapse.output}")
            bt.logging.info(f"  - Output type: {type(synapse.output)}")
            
            # Final validation
            if synapse.output is None:
                bt.logging.warning("⚠ Output is None after setting! Using empty dict")
                synapse.output = {}
            
            if not isinstance(synapse.output, dict):
                bt.logging.warning(f"⚠ Output is not dict, it's {type(synapse.output)}! Converting...")
                synapse.output = {}
            
            bt.logging.info("=" * 60)
            bt.logging.info("✓ Successfully prepared synapse with optimized system prompt")
            bt.logging.info("=" * 60)
            
            return synapse
            
        except Exception as e:
            bt.logging.error("=" * 60)
            bt.logging.error(f"✗ Error in forward() execution: {e}", exc_info=True)
            bt.logging.error("=" * 60)
            
            # Ensure output is set even on error
            synapse.output = {}
            return synapse

    def blacklist(
        self, synapse: OptimizePrompt
    ) -> typing.Tuple[bool, str]:
        """Synchronous blacklist handler for OptimizePrompt"""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return True, "Missing dendrite or hotkey"

        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            if not self.config.blacklist.allow_non_registered:
                bt.logging.trace(
                    f"Blacklisting un-registered hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Unrecognized hotkey"

        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        
        if self.config.blacklist.force_validator_permit:
            if not self.metagraph.validator_permit[uid]:
                bt.logging.warning(
                    f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Non-validator hotkey"

        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    def priority(self, synapse: OptimizePrompt) -> float:
        """Synchronous priority handler for OptimizePrompt"""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return 0.0

        caller_uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        priority = float(self.metagraph.S[caller_uid])
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("✓ Miner is now active and ready to process requests.")
        while True:
            time.sleep(5)