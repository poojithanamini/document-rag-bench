"""Direct pretrained-model execution; models are lazy-loaded once per converter."""
import torch
from pathlib import Path
from transformers import AutoImageProcessor, AutoModelForObjectDetection, DetrForSegmentation
from transformers.utils.hub import cached_file

DETECTION = "microsoft/table-transformer-detection"
STRUCTURE = "microsoft/table-transformer-structure-recognition-v1.1-all"
LAYOUT = "cmarkea/detr-layout-detection"


class Detector:
    def __init__(self, model_id, device="cpu"):
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        # Older TATR checkpoints specify only longest_edge. New Transformers
        # requires both edge limits; equal limits preserve max-edge resizing.
        if "longest_edge" in self.processor.size and "shortest_edge" not in self.processor.size:
            edge = self.processor.size["longest_edge"]
            self.processor.size = {"shortest_edge": edge, "longest_edge": edge}
        model_class = DetrForSegmentation if model_id == LAYOUT else AutoModelForObjectDetection
        self.model = model_class.from_pretrained(model_id).to(device).eval()
        self.device = device
        config_path = cached_file(model_id, "config.json", local_files_only=True)
        self.revision = Path(config_path).parent.name if config_path else None

    def predict(self, image, threshold):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=threshold,
            target_sizes=torch.tensor([[image.height, image.width]], device=self.device),
        )[0]
        return [{"label": self.model.config.id2label[int(label)],
                 "score": float(score), "bbox": box.tolist()}
                for label, score, box in zip(result["labels"], result["scores"], result["boxes"])]
