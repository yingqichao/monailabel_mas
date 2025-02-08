
class Args:
    """
    general
    """
    mode: str = "2p5d_pe"                           ## 2d, 2p5d or 3d
    pretrain: str = "best_2p5d_pe_default_2p5d_448_forcesave_231.pth" 
    # finetuned with negative sample: "best_2p5d_pe_default_2p5d_448_forcesave_67.pth" #[]"best_2p5d_default_2p5d_448_forcesave_29.pth"                           ## checkpoint name
    model: str = "default"                       ## signature for model arch
    signature: str = "2p5d_448_with_neg"                  ## signature for experiment
    dataset_basedir: str = "/raid" #"/media/yingqichao/T7/monailabel"               ## base dir for storage (depending on host)
    model_basedir: str = "/raid"
    strict_load: bool = True
    """
    workflow related
    """
    visualize_negative: bool = False             ## also plot results on negative slices in pngs
    task: str = "train"                                 ## visualize preds on all slices, skip training
    skip_data_prep: bool = False                  ## skip data prepare if using the code in monailabel
    no_eval: bool = False
    """
    loss related
    """
    enable_sdf: bool = False
    """
    task related
    """
    min_tumor_size_required: int = 20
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
    get_negative_sample: int = 1
    with_slice_ids: bool = False
    absolute_reshape: bool = False
    downscale_2d: bool = False
    rand_Z_flip: bool = False
    """
    model training setting (e.g., input shape, etc.)
    """
    train_rate: float = 0.9                      ## train-val split (DEFAULT 9-1) 
    spatial_size: int = 448
    Z_size: int = 64
    batch_size: int = 1
    num_epoch: int = 1000

    """
    model validation setting (e.g., input shape, etc.)
    """      

    val_interval:int = 2
    val_epoch_thresh: int = -1
    val_spatial_size: int = 448
    """
    model testing setting (e.g., input shape, etc.)
    """   
    test_interval:int = 2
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