import torch
from diffusers import StableDiffusionPipeline

print("Loading AI Model...")

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32
)

device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = pipe.to(device)

print("AI Model Loaded Successfully!")

prompt = "A futuristic luxury city at sunset, beautiful skyscrapers, flying cars, cinematic lighting, ultra realistic, highly detailed"

print("Generating Image...")

image = pipe(
    prompt,
    num_inference_steps=25,
    guidance_scale=7.5
).images[0]

image.save("generated_image.png")

print("Image Generated Successfully!")