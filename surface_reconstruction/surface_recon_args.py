import argparse


def add_args(parser):
    parser.add_argument('--logdir', type=str, default='./log/', help='log directory')
    parser.add_argument('--model_name', type=str, default='model', help='trained model name')
    parser.add_argument('--seed', type=int, default=3627473, help='random seed')
    parser.add_argument('--data_path', type=str, help='path to input dir')
    parser.add_argument('--n_samples', type=int, default=10000,
                        help='numbers of epochs')
    parser.add_argument('--n_points', type=int, default=15000, help='number of points in each point cloud')
    parser.add_argument('--grid_res', type=int, default=128, help='uniform grid resolution')
    parser.add_argument('--grid_size', type=float, default=4, help='uniform grid size')

    # training parameters
    parser.add_argument('--num_epochs', type=int, default=1, help='always be 1')
    parser.add_argument('--lr', type=float, default=5e-5, help='initial learning rate')
    parser.add_argument('--grad_clip_norm', type=float, default=10.0, help='Value to clip gradients to')
    parser.add_argument('--batch_size', type=int, default=1, help='number of samples in a minibatch')
    parser.add_argument('--load_path', type=str, default=None)

    # Network architecture and loss
    parser.add_argument('--init_type', type=str, default='mfgi',
                        help='initialization type siren | geometric_sine | geometric_relu | mfgi')
    parser.add_argument('--decoder_hidden_dim', type=int, default=256, help='length of decoder hidden dim')
    parser.add_argument('--decoder_n_hidden_layers', type=int, default=4, help='number of decoder hidden layers')
    parser.add_argument('--latent_size', type=int, default=0)
    parser.add_argument('--nl', type=str, default='sine', help='type of non linearity sine | relu')
    parser.add_argument('--sphere_init_params', nargs='+', type=float, default=[1.6, 0.1],
                        help='radius and scaling')
    parser.add_argument('--udf', action='store_true', help='enable udf')
    parser.add_argument('--output_any', action='store_true')
    parser.add_argument('--slim_output', action='store_true',
                        help='only write meshes: skip model checkpoints, grid values, '
                             'ras_p, samplings and source-file backups')

    parser.add_argument('--loss_type', type=str, default='siren_wo_e_wo_n_w_morse')
    parser.add_argument('--decay_params', nargs='+', type=float, default=[5, 0.2, 5, 0.4, 0.001, 0],
                        help='epoch number to evaluate')
    parser.add_argument('--morse_type', type=str, default='l1', help='divergence term norm l1 | l2')
    parser.add_argument('--morse_decay', type=str, default='linear',
                        help='divergence term importance decay none | step | linear')
    parser.add_argument('--loss_weights', nargs='+', type=float, default=[7e3, 6e2, 6e2, 5e1, 0, 10],
                        help='loss terms weights sdf | inter | normal | eikonal | div | morse')
    parser.add_argument('--bidirectional_morse', action='store_true')
    parser.add_argument('--morse_near', action='store_true')

    # --- staged loss schedule ------------------------------------------------
    # Every bound is "after N", i.e. inactive while iter <= N, active from N+1.
    # The defaults reproduce the paper's schedule (Sec. 5.2: a 200-step
    # initialization stage followed by 800 steps of the full optimization) and
    # the constants that used to be hardcoded in models/losses.py.
    parser.add_argument('--iso_after', type=int, default=200,
                        help='length of the initialization stage: until this many '
                             'iterations have passed the zero-isosurface sample set S '
                             'is not extracted at all, and the Poisson solve and the '
                             'Eikonal term use the stroke points Gamma alone')
    parser.add_argument('--smooth_after', type=int, default=None,
                        help='iteration after which L_smooth enters the loss. '
                             'defaults to iso_after (they start together, as in the '
                             'paper); clamped up to iso_after since L_smooth needs S. '
                             'set it higher to sample S for the Poisson/Eikonal terms '
                             'while leaving the smoothness term off for longer')
    parser.add_argument('--smooth_refine_after', type=int, default=600,
                        help='iteration after which L_smooth drops its magnitude half '
                             'and penalises only the variation of the shape operator, '
                             'restricted to samples far from the strokes')
    parser.add_argument('--smooth_refine_dist', type=float, default=0.004,
                        help='distance from the strokes beyond which samples count '
                             'towards the refined L_smooth')
    parser.add_argument('--dpsr_normalize_off', nargs=2, type=int, default=[100, 600],
                        metavar=('START', 'END'),
                        help='iteration range (exclusive, inclusive) over which the '
                             'rasterized gradient field is NOT normalized before the '
                             'Poisson solve')
    parser.add_argument('--cc_weight', type=float, default=0.0,
                        help='weight of the curve-consistency term. 0 disables it and '
                             'skips the k-NN search that feeds it')
    return parser


def get_args():
    parser = argparse.ArgumentParser()
    parser = add_args(parser)
    args = parser.parse_args()
    return args
