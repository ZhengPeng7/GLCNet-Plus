import argparse


def main():
    parser = argparse.ArgumentParser(description='Print config values for shell scripts.')
    parser.add_argument('--print_task', action='store_true', help='print task data_dir name')
    parser.add_argument('--print_train_num_processes', action='store_true', help='print the number of training processes (= GPUs)')
    parser.add_argument('--print_eval_on_all_processes', action='store_true', help='print whether several processes share an evaluation')
    parser.add_argument('--print_eval_only_last_ckpt', action='store_true', help='print whether training evaluates and saves only the last epoch')
    args = parser.parse_args()

    if args.print_task:
        from .config import Config
        cfg = Config()
        print(cfg.dataset_settings[cfg.task]['data_dir'])
    if args.print_train_num_processes:
        from .config import Config
        print(Config().train_num_processes)
    if args.print_eval_on_all_processes:
        from .config import Config
        print(Config().eval_on_all_processes)
    if args.print_eval_only_last_ckpt:
        from .config import Config
        print(Config().eval_only_last_ckpt)


if __name__ == '__main__':
    main()
