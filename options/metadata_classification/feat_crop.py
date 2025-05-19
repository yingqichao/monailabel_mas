
class Args:
    """
    general
    """
    mode: str = "metadata_class"                           ## 2d, 2p5d or 3d
    ## previous: 17
    ### latest best 0303: RANK 0 EPOCH 322 BEST 0.6543901872695951 (104)
    pretrain: str = None #"metadata_class/metadata_class_feat_crop/best_metadata_class_default_metadata_class_feat_crop_forcesave_139.pth" ## 29
    # pretrain: str = "metadata_class/metadata_class_feat_crop/best_metadata_class_default_metadata_class_feat_crop_forcesave_79.pth"
    model: str = "default"                       ## signature for model arch
    signature: str = "metadata_class_feat_crop"                  ## signature for experiment
    dataset_basedir: str = "/raid" #"/media/yingqichao/T7/monailabel"               ## base dir for storage (depending on host)
    model_basedir: str = "/raid"
    strict_load: bool = True
    phase: str = "A"

    use_same_distribution: bool = True

    backbone_pretrain: str = "2p5d_pe_sdf/2p5d_384_sdf/best_2p5d_pe_sdf_default_2p5d_384_sdf_forcesave_104.pth"
    feat_crop: bool = True
    """
    workflow related
    """
    visualize_negative: bool = False             ## also plot results on negative slices in pngs
    # task: str = "train"                                 ## visualize preds on all slices, skip training
    skip_data_prep: bool = False                  ## skip data prepare if using the code in monailabel
    no_eval: bool = False
    """
    loss related
    """
    enable_sdf: bool = True
    """
    task related
    """
    min_tumor_size_required: int = 10
    hyperparam_negative: float = 0.2
    norm_intensity: bool = True
    """
    model arch related
    """
    detach_neg: bool = False                      ## detach modules for aux tasks from backbone
    normalized: bool = False                      ## use normalized CT images
    pancreas: bool = True                        ## include pancreas mask in data loading (DEFAULT)
    metadata: bool = False                        ## load and predict metadata (diagnosis provided by hospital)
    Z_kernel_size: int = 5
    """
    data loader setting
    """
    get_negative_sample: int = 0
    with_slice_ids: bool = False
    absolute_reshape: bool = False
    downscale_2d: bool = False
    rand_Z_flip: bool = False
    """
    model training setting (e.g., input shape, etc.)
    """
    train_rate: float = 0.9                      ## train-val split (DEFAULT 9-1) 
    spatial_size: int = 384
    Z_size: int = 96
    batch_size: int = 1
    num_epoch: int = 1000

    """
    model validation setting (e.g., input shape, etc.)
    """      

    val_interval:int = 100
    val_epoch_thresh: int = -1
    val_spatial_size: int = 384
    """
    model testing setting (e.g., input shape, etc.)
    """   
    test_interval:int = -1
    test_epoch_thresh: int = 500
    test_metric_thresh: float = 0.5

    """
    writer related
    """
    debug_logger: bool = False                   ## using logger file for debugiing (should only enable in debug)
    disable_tb: bool = True                      ## disable tensorboard (in construction)
    """
    deepspeed related ()
    """
    enable_deepspeed: bool = True                ## enable deepspeed (DEFAULT)
    checkpoint_json: str = "checkpoint.json"     ## checkpoint info for inference engine
    enable_bf16: bool = False                    ## enable bfloat16 (DEFAULT False, has performance issue!)
    # local_rank: int = -1                         ## placeholder of rank required by deepspeed
    """
    misc. (relatively stable)
    """
    img_ext: str = "png"                         ## image format extention for logging images
    

    """
    below are definitions for constants (to avoid mis-spelling!)
    """
    EVAL = "eval"
    TRAIN = "train"
    TEST = "test"