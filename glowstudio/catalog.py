"""Explainable, editable style catalog. Recommendations are aesthetic suggestions."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Style:
    name: str
    description: str
    prompt: str
    area: str = "standard"

HAIR = {
    "Textured crop": Style("Textured crop", "Short sides, soft choppy texture on top.", "natural short textured crop haircut, choppy short hair on the crown, neat tapered sides"),
    "Modern quiff": Style("Modern quiff", "Lift at the front with neatly tapered sides.", "modern swept-up quiff haircut, natural lifted front, textured crown, neatly tapered sides", "volume"),
    "Side part": Style("Side part", "Classic swept parting with balanced volume.", "classic neatly styled side part haircut, defined natural parting, subtle volume, tidy temples"),
    "Crew cut": Style("Crew cut", "Short, low-maintenance cut with a clean outline.", "natural realistic short crew cut haircut, close tapered sides, short slightly longer top"),
    "Buzz cut": Style("Buzz cut", "Evenly short hair with a precise hairline.", "realistic evenly short buzz cut, very short natural hair, visible scalp texture, natural hairline"),
    "Slick back": Style("Slick back", "Hair swept backwards with gentle volume.", "natural medium short slicked back hairstyle, brushed backward away from the forehead, neat sides", "volume"),
    "Curly top": Style("Curly top", "Defined curls and a soft, shaped silhouette.", "realistic natural short curly textured hairstyle, defined curls on top, neatly shaped sides", "volume"),
    "Middle part": Style("Middle part", "Relaxed center part with flowing sides.", "natural medium length center parted curtain hairstyle, realistic gently swept sides, soft texture", "volume"),
    "Pompadour": Style("Pompadour", "A high swept front and clean sides.", "natural modern pompadour haircut, high swept back front, controlled volume, tapered sides", "volume"),
    "Soft waves": Style("Soft waves", "Medium-length waves with movement.", "natural medium length layered wavy hairstyle, loose defined waves around the head, realistic texture", "volume"),
    "Low taper": Style("Low taper", "Natural top with a clean, subtle fade.", "natural low taper haircut, subtly faded temples, neatly shaped top with soft texture"),
}

BEARD = {
    "Clean shave": Style("Clean shave", "A clean-shaven look with natural skin texture.", "completely clean shaven chin, cheeks and upper lip, natural skin texture, no facial hair"),
    "Light stubble": Style("Light stubble", "Short, subtle growth along the jaw.", "realistic short light beard stubble along jaw and chin with natural subtle mustache, individual short hair"),
    "Heavy stubble": Style("Heavy stubble", "A denser, defined stubble look.", "realistic dense short beard stubble, natural individual dark hairs, neatly trimmed cheek line and jaw"),
    "Short boxed": Style("Short boxed", "A neat, structured short beard.", "realistic short boxed beard, neatly trimmed cheek lines, defined jawline, connected short mustache"),
    "Full beard": Style("Full beard", "Fuller coverage with a groomed neckline.", "realistic well-groomed natural full beard, dense short to medium length facial hair, neatly connected mustache", "full"),
    "Goatee": Style("Goatee", "Concentrates definition around the chin.", "realistic neatly trimmed goatee on chin and connected mustache, clean shaven cheeks"),
    "Van Dyke": Style("Van Dyke", "A separate mustache and pointed chin beard.", "realistic Van Dyke beard, separated neat mustache and pointed short chin beard, clean shaven cheeks", "full"),
    "Anchor beard": Style("Anchor beard", "A slender beard following the jaw and chin.", "realistic short anchor shaped beard on chin and lower jaw, separate neat short mustache, clean shaven cheeks"),
}

SHAPES = {
    "Oval": (["Textured crop", "Side part", "Modern quiff"], ["Light stubble", "Short boxed", "Clean shave"], "Balanced proportions offer flexibility across different styles."),
    "Round": (["Modern quiff", "Pompadour", "Low taper"], ["Short boxed", "Goatee", "Van Dyke"], "A little height and defined edges can create a more angular silhouette."),
    "Square": (["Textured crop", "Crew cut", "Soft waves"], ["Light stubble", "Heavy stubble", "Goatee"], "Soft texture can complement a pronounced jawline."),
    "Oblong": (["Middle part", "Side part", "Textured crop"], ["Short boxed", "Full beard", "Light stubble"], "Moderate top height and some side volume can balance longer proportions."),
    "Heart": (["Middle part", "Soft waves", "Side part"], ["Full beard", "Short boxed", "Heavy stubble"], "Soft sides and a fuller lower face can balance a narrow chin."),
    "Diamond": (["Soft waves", "Curly top", "Side part"], ["Short boxed", "Full beard", "Light stubble"], "Soft volume at the temples and chin can complement prominent cheekbones."),
}

def recommended(shape, kind):
    catalog = HAIR if kind == "Hair" else BEARD
    keys = SHAPES[shape][0 if kind == "Hair" else 1]
    return keys + [name for name in catalog if name not in keys]

def prompt_for(hair=None, beard=None, color="Keep natural color"):
    details = []
    if hair:
        details.append(HAIR[hair].prompt)
        if color != "Keep natural color":
            details.append(f"natural-looking {color.lower()} scalp hair")
        else:
            details.append("hair color consistent with the original photo")
    if beard:
        details.append(BEARD[beard].prompt)
    return ", ".join(details + [
        "photorealistic grooming result", "individual natural hair strands",
        "same person, same expression, same camera angle and lighting",
        "natural skin and hair texture"
    ])
