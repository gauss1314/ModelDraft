"""日级明细表 -> 序列缓存（memmap）。"""

from _common import config_from, parser

from churnseq.config import seq_cache_dir
from churnseq.data.build_cache import build_sequence_cache

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--max-users", type=int, default=None, help="抽样用户数，默认全部")
    args = p.parse_args()
    cfg = config_from(args)
    build_sequence_cache(cfg, seq_cache_dir(cfg), max_users=args.max_users, seed=int(cfg.seed))
