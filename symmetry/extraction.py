#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Extraktion von Patch-Merkmalen mittels Vision-Transformer-Backbones."""

from abc import ABC, abstractmethod

import torch
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelExtractor(ABC):
    PATCH_SIZE: int

    @abstractmethod
    def get_patch_tokens(self, image, proc_width, proc_height) -> torch.Tensor:
        """Liefert Patch-Tokens der Form (N, feature_dim)."""
        ...

# Kapitel 2.2.1
class DinoExtractor(ModelExtractor):

    PATCH_SIZE = 16
    num_special_tokens = 5
    #model_name= "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    model_name = "facebook/dinov3-vits16-pretrain-lvd1689m"
    processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()

    # Die Initialisierung kommt aus der Dokumentation von DINOv3
    def get_patch_tokens(self, image, proc_width, proc_height) -> torch.Tensor:

        model_inputs = {
            k: v.to(device)
            for k, v in self.processor(
                images=image,
                return_tensors="pt",
                size={"height": proc_height, "width": proc_width},
            ).items()
        }
        with torch.no_grad():
            model_output = self.model(**model_inputs)
        all_tokens = model_output.last_hidden_state[0]
        patch_tokens = all_tokens[self.num_special_tokens:, :]
        return patch_tokens

# Kapitel 2.2.2
class FrancaExtractor(ModelExtractor):

    PATCH_SIZE = 14

    def __init__(self, use_rasa_head=True):
        self.use_rasa_head = use_rasa_head
        self.model = (
            torch.hub.load('valeoai/Franca', 'franca_vitl14', weights='LAION',
                            use_rasa_head=use_rasa_head, img_size=518)
            .to(device)
        )
        self.model.eval()

    #Die Initialisierung kommt aus der Dokumentation von Franca
    def get_patch_tokens(self, image, proc_width, proc_height) -> torch.Tensor:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

        x = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            feats = self.model.forward_features(x, use_rasa_head=self.use_rasa_head)

        tokens = feats.get("patch_token_rasa") if self.use_rasa_head else feats.get("x_norm_patchtokens")

        return tokens[0]

# Einstellen des Vision-Transformer-Backbones, der für die Patch-Feature-Extraktion verwendet werden soll.
_extractor: ModelExtractor = DinoExtractor()

PATCH_SIZE = _extractor.PATCH_SIZE

# Siehe All-But-The-Top (Kapitel 2.3)
def remove_top_components(features_flat, D):
    """Entfernt die obersten D Hauptkomponenten aus einer Menge von Feature-Vektoren."""
    features_flat = features_flat - features_flat.mean(dim=0)
    _, _, Vh = torch.linalg.svd(features_flat, full_matrices=False)
    top = Vh[:D]
    proj = (features_flat @ top.T) @ top
    return features_flat - proj


def extract_features(image, D=3):
    """Extrahiert Patch-Merkmale und gibt ein (H, W, feature_dim)-Tensor zurück."""
    width, height = image.size
    proc_width = round(width / PATCH_SIZE) * PATCH_SIZE
    proc_height = round(height / PATCH_SIZE) * PATCH_SIZE

    patch_tokens = _extractor.get_patch_tokens(image, proc_width, proc_height)

    if D > 0:
        patch_tokens = remove_top_components(patch_tokens, D)

    grid_height = proc_height // PATCH_SIZE
    grid_width = proc_width // PATCH_SIZE
    feature_dim = patch_tokens.shape[-1]
    return patch_tokens.reshape(grid_height, grid_width, feature_dim)
