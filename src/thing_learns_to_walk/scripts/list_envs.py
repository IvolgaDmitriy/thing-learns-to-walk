"""List the project's registered hand tasks with a normal successful exit status."""

from mjlab.scripts.list_envs import list_environments


def main():
    list_environments(keyword="WujiHand2-Velocity-")


if __name__ == "__main__":
    main()
