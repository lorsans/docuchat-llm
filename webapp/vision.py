import anthropic
import base64
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()


def encode_image(filepath: str) -> tuple[str, str]:
    """Legge un'immagine e la converte in base64."""
    ext = filepath.split(".")[-1].lower()
    media_types = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp"
    }
    media_type = media_types.get(ext, "image/jpeg")

    with open(filepath, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    return data, media_type


def analyze_image(image_bytes: bytes, media_type: str, prompt: str) -> str:
    data = base64.standard_b64encode(image_bytes).decode("utf-8")

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system="Sei un assistente esperto nell'analisi visiva. Rispondi in italiano in testo semplice senza markdown.",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": data
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }]
    )
    return response.content[0].text