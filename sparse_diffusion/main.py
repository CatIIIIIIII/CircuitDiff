import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pathlib

import torch
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

import utils
from diffusion_model_sparse import DiscreteDenoisingDiffusion
from metrics.molecular_metrics import TrainMolecularMetricsDiscrete
from metrics.circuit_metrics import TrainCircuitMetricsDiscrete
from diffusion.extra_features import DummyExtraFeatures, ExtraFeatures
from sparse_diffusion.metrics.sampling_metrics import SamplingMetrics


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    dataset_config = cfg["dataset"]
    pl.seed_everything(cfg.train.seed)

    print("creating datasets")

    if dataset_config["name"] == "qm9":
        from datasets import qm9_dataset

        datamodule = qm9_dataset.QM9DataModule(cfg)
        dataset_infos = qm9_dataset.QM9Infos(datamodule=datamodule, cfg=cfg)
        train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    elif dataset_config["name"] == "nlst_sog":
        from datasets import sog_nlst_dataset
        datamodule = sog_nlst_dataset.SOGNLSTDataModule(cfg)
        dataset_infos = sog_nlst_dataset.SOGNLSTInfos(datamodule=datamodule, cfg=cfg)
        train_metrics = TrainCircuitMetricsDiscrete(dataset_infos)
    elif dataset_config["name"] == "sog_nlst_combined":
        from datasets import sog_nlst_combined_dataset
        datamodule = sog_nlst_combined_dataset.SOGNLSTCombinedDataModule(cfg)
        dataset_infos = sog_nlst_combined_dataset.SOGNLSTCombinedInfos(
            datamodule=datamodule, cfg=cfg
        )
        train_metrics = TrainCircuitMetricsDiscrete(dataset_infos)
    else:
        raise NotImplementedError("Unknown dataset {}".format(cfg["dataset"]))

    dataloaders = None
    domain_features = DummyExtraFeatures()

    ef = cfg.model.extra_features
    edge_f = cfg.model.edge_features
    extra_features = (
        ExtraFeatures(
            eigenfeatures=cfg.model.eigenfeatures,
            edge_features_type=edge_f,
            dataset_info=dataset_infos,
            num_eigenvectors=cfg.model.num_eigenvectors,
            num_eigenvalues=cfg.model.num_eigenvalues,
            num_degree=cfg.model.num_degree,
            dist_feat=cfg.model.dist_feat,
            use_positional=cfg.model.positional_encoding,
        )
        if ef is not None
        else DummyExtraFeatures()
    )

    dataset_infos.compute_input_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
    )

    val_sampling_metrics = SamplingMetrics(
        dataset_infos, test=False, dataloaders=dataloaders
    )
    test_sampling_metrics = SamplingMetrics(
        dataset_infos, test=True, dataloaders=dataloaders
    )
    model_kwargs = {
        "dataset_infos": dataset_infos,
        "train_metrics": train_metrics,
        "extra_features": extra_features,
        "domain_features": domain_features,
        "val_sampling_metrics": val_sampling_metrics,
        "test_sampling_metrics": test_sampling_metrics,
    }

    utils.create_folders(cfg)

    print("creating model")
    
    # Use conditional diffusion model if configured
    if cfg.model.get("conditional", False):
        from diffusion_model_conditional import ConditionalDiscreteDenoisingDiffusion
        model = ConditionalDiscreteDenoisingDiffusion(cfg=cfg, **model_kwargs)
        # Set test dataset for conditional sampling
        model.set_test_dataset(datamodule.test_dataset)
    else:
        model = DiscreteDenoisingDiffusion(cfg=cfg, **model_kwargs)

    callbacks = []
    if cfg.train.save_model:
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"checkpoints/{cfg.general.name}",
            filename="{epoch}",
            monitor="val/epoch_NLL",
            save_top_k=15,
            mode="min",
            every_n_epochs=1,
            save_last=True,
        )
        last_ckpt_save = ModelCheckpoint(
            dirpath=f"checkpoints/{cfg.general.name}",
            filename="last",
            every_n_epochs=1,
        )
        callbacks.append(last_ckpt_save)
        callbacks.append(checkpoint_callback)

    name = cfg.general.name
    if name == "debug":
        print("[WARNING]: Run is called 'debug' -- it will run with fast_dev_run. ")

    use_gpu = cfg.general.gpus > 0 and torch.cuda.is_available()

    # Determine strategy based on number of GPUs and platform
    # DDP requires NCCL which is not available on Windows
    # Use single GPU strategy for 1 GPU, or auto strategy
    if use_gpu and cfg.general.gpus > 1:
        # Multiple GPUs: use DDP on Linux, but not on Windows
        import platform
        if platform.system() == "Windows":
            # Windows doesn't support NCCL, use gloo backend or fallback to single GPU
            print("Warning: Multiple GPUs detected on Windows. DDP with NCCL is not supported.")
            print("Falling back to single GPU training. Set gpus=1 to suppress this warning.")
            strategy = "auto"
            devices = 1
        else:
            strategy = "ddp"
            devices = cfg.general.gpus
    elif use_gpu and cfg.general.gpus == 1:
        # Single GPU: use auto strategy (no DDP needed)
        strategy = "auto"
        devices = 1
    else:
        # CPU training
        strategy = "auto"
        devices = 1

    # Get progress_bar setting from config, default to False if not specified
    enable_progress_bar = cfg.train.get("progress_bar", False)

    tensorboard_dir = cfg.general.get("tensorboard_dir", "tb_logs")
    tb_logger = TensorBoardLogger(save_dir=str(tensorboard_dir), name=cfg.general.name)

    trainer = pl.Trainer(
        gradient_clip_val=cfg.train.clip_grad,
        strategy=strategy,
        accelerator="gpu" if use_gpu else "cpu",
        devices=devices,
        val_check_interval=cfg.general.val_check_interval,
        max_epochs=cfg.train.n_epochs,
        check_val_every_n_epoch=cfg.general.check_val_every_n_epochs,
        fast_dev_run=cfg.general.name == "debug",
        callbacks=callbacks,
        log_every_n_steps=50 if name != "debug" else 1,
        enable_progress_bar=enable_progress_bar,
        logger=tb_logger,
        num_sanity_val_steps=getattr(cfg.general, 'num_sanity_val_steps', 2),
    )

    if not cfg.general.test_only and not cfg.general.generated_path:
        trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.general.resume)
        run_test = cfg.general.get("run_test_after_train", False)
        if cfg.general.name != "debug" and run_test:
            trainer.test(model, datamodule=datamodule)
    else:
        # Start by evaluating test_only_path
        pl.seed_everything(1000)
        trainer.test(model, datamodule=datamodule, ckpt_path=cfg.general.test_only)
        if cfg.general.evaluate_all_checkpoints:
            directory = pathlib.Path(cfg.general.test_only).parents[0]
            print("Directory:", directory)
            files_list = os.listdir(directory)
            for file in files_list:
                if ".ckpt" in file:
                    ckpt_path = os.path.join(directory, file)
                    if ckpt_path == cfg.general.test_only:
                        continue
                    print("Loading checkpoint", ckpt_path)
                    utils.setup_wandb(cfg)
                    trainer.test(model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
