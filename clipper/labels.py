"""Small white rounded labels (handle badge, speaker name tags), drawn with Pillow and overlaid on the video (no libass opaque boxes)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SS = 2   # supersampling for smooth rounded corners
BOLD = Path(__file__).resolve().parent.parent / "fonts-ui" / "Poppins-Bold.ttf"

def make_label(text, out_png, px):
    """Small white rounded label with black Poppins Bold text (handle badge, speaker name tags). Pillow instead of a libass opaque box."""
    f = ImageFont.truetype(str(BOLD), int(px * SS))
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    tw = probe.textlength(text, font=f)
    padx, pady = int(px * 0.55 * SS), int(px * 0.32 * SS)
    w, h = int(tw + 2 * padx), int(px * 1.0 * SS + 2 * pady)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=int(px * 0.3 * SS), fill=(255, 255, 255, 255))
    d.text((padx, pady + int(px * 0.78 * SS)), text, font=f, fill=(10, 10, 10, 255), anchor="ls")
    im = im.resize((w // SS, h // SS), Image.LANCZOS); im.save(out_png)
    return {"path": str(out_png), "w": im.width, "h": im.height}
