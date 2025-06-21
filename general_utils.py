def print_args(args):
    """Print arguments in a nicely formatted box."""
    args_dict = vars(args)

    # Find the longest argument name for padding
    max_len = max([len(k) for k in args_dict.keys()])

    # Create a box with borders
    print("\n" + "=" * (max_len + 23))
    print(f"{'ARGUMENTS':^{max_len + 23}}")
    print("=" * (max_len + 23))

    # Print each argument
    for k, v in args_dict.items():
        print(f"║ {k:<{max_len}} │ {v}")

    print("=" * (max_len + 23) + "\n")
