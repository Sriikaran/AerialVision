import argparse
from mmengine.config import Config
from mmengine.runner import Runner

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    
    # load config
    cfg = Config.fromfile(args.config)
    
    # override work_dir if specified
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
        
    # build the runner from config
    runner = Runner.from_cfg(cfg)
    
    # start training
    runner.train()

if __name__ == '__main__':
    main()
