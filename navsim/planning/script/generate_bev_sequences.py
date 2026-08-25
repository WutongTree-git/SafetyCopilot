import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from pathlib import Path
import matplotlib.pyplot as plt
from navsim.planning.script.builders.logging_builder import build_logger
from navsim.common.dataloader import SceneLoader, SensorConfig
from navsim.visualization.plots import plot_bev_frame
import logging

logger = logging.getLogger(__name__)

def generate_bev_images_for_scene(scene, output_dir: Path):
    """
    Generate BEV images for each frame in a scene and save them to the specified directory.
    
    :param scene: navsim Scene object containing multiple frames
    :param output_dir: Path object representing the directory to save images
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx in range(len(scene.frames)):
        fig, ax = plot_bev_frame(scene, frame_idx)
        bev_image_path = output_dir / f"frame_{frame_idx}_bev.png"
        fig.savefig(bev_image_path, format="png", bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved BEV image for frame {frame_idx} to {bev_image_path}")

@hydra.main(config_path="config/pdm_scoring", config_name="default_run_pdm_score")
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    logger.info("Starting BEV sequence generation...")

    # Initialize SceneLoader
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )

    # Get all scene tokens
    tokens = scene_loader.tokens
    logger.info(f"Found {len(tokens)} scenarios to process.")

    # Create output directory
    output_dir = Path(cfg.output_dir) / "bev_sequences"
    output_dir.mkdir(parents=True, exist_ok=True)

    for token in tokens:
        try:
            # Load scene
            scene = scene_loader.get_scene_from_token(token)
            # Generate BEV image sequence for this scene
            scene_output_dir = output_dir / token
            generate_bev_images_for_scene(scene, scene_output_dir)
        except Exception as e:
            logger.warning(f"Failed to process token {token}: {e}")

    logger.info("BEV sequence generation completed.")

if __name__ == "__main__":
    main()