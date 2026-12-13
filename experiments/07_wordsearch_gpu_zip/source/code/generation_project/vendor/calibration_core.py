import numpy as np
import cv2
ALPHABET="etaoinshrdlucmfwypvbgkjqxz"

def mutations(word: str) -> list[str]:
    out = {letter + word for letter in ALPHABET}
    out.update(word + letter for letter in ALPHABET)
    for index in range(len(word)):
        replacement = ALPHABET[(ALPHABET.find(word[index].lower()) + index + 3) % len(ALPHABET)]
        if replacement != word[index].lower():
            out.add(word[:index] + replacement + word[index + 1:])
    for index in range(len(word) - 1):
        if word[index] != word[index + 1]:
            out.add(word[:index] + word[index + 1] + word[index] + word[index + 2:])
    out.discard(word)
    return sorted(out)

def kernel_from_spec(block: dict) -> np.ndarray:
    values = np.array([float(value) for value in block["k"].split()], dtype=np.float32)
    return np.flip(values.reshape(block["kernel_h"], block["patch_w"]))

def response_map(page_gray: np.ndarray, spec: dict) -> np.ndarray:
    page_inv = (255.0 - page_gray.astype(np.float32)) / 255.0
    aligned = []
    for block in spec["blocks"]:
        response = cv2.filter2D(page_inv, -1, kernel_from_spec(block), borderType=cv2.BORDER_CONSTANT)
        response = np.clip(response / block["max"], 0.0, 1.0)
        dx = block["dx"]
        if dx:
            shifted = np.zeros_like(response)
            if dx < response.shape[1]:
                shifted[:, :response.shape[1] - dx] = response[:, dx:]
            response = shifted
        aligned.append(response)
    return np.minimum.reduce(aligned)
