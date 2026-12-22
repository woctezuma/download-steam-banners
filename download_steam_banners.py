"""Download Steam store images from cached app details."""

import argparse
import asyncio
import json
from pathlib import Path

import aiofiles
import aiohttp

DEFAULT_INPUT_DIR = Path('data')
DEFAULT_OUTPUT_DIR = Path('data')
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def get_app_ids(input_dir=None):
    input_path = DEFAULT_INPUT_DIR if input_dir is None else Path(input_dir)
    app_id_filename = input_path / 'successful_appIDs.txt'

    with app_id_filename.open(encoding='utf8') as f:
        return {line.strip() for line in f if line.strip()}


def get_app_details(app_id, input_dir=None):
    input_path = DEFAULT_INPUT_DIR if input_dir is None else Path(input_dir)
    json_filename = input_path / 'appdetails' / f'appID_{app_id}.json'

    with json_filename.open(encoding='utf8') as f:
        return json.load(f)


def get_image_file_name(app_id, sub_folder_name=None, output_dir=None):
    output_path = DEFAULT_OUTPUT_DIR if output_dir is None else Path(output_dir)
    if sub_folder_name:
        output_path /= sub_folder_name.strip('/\\')

    return str(output_path / f'{app_id}.jpg')


def get_banner_file_name(app_id, output_dir=None):
    return get_image_file_name(app_id, output_dir=output_dir)


def get_screenshot_file_name(
    app_id,
    screenshot_index=0,
    is_thumbnail=True,
    output_dir=None,
):
    sub_folder_name = f'screenshot_{screenshot_index}'
    if is_thumbnail:
        sub_folder_name += '_thumbnail'

    return get_image_file_name(
        app_id,
        sub_folder_name=sub_folder_name,
        output_dir=output_dir,
    )


def get_background_file_name(app_id, output_dir=None):
    return get_image_file_name(
        app_id,
        sub_folder_name='background',
        output_dir=output_dir,
    )


def get_banner_url(app_details):
    return app_details['header_image']


def get_screenshot_url(app_details, screenshot_index=0, is_thumbnail=True):
    size_key = 'path_thumbnail' if is_thumbnail else 'path_full'
    return app_details['screenshots'][screenshot_index][size_key]


def get_background_url(app_details):
    return app_details['background']


def get_image_url(app_details, image_type, screenshot_index, is_thumbnail):
    if image_type == 'screenshot':
        return get_screenshot_url(app_details, screenshot_index, is_thumbnail)
    if image_type == 'background':
        return get_background_url(app_details)
    if image_type == 'banner':
        return get_banner_url(app_details)
    raise ValueError(f'Unsupported image type: {image_type}')


def get_image_file_name_for_type(
    app_id,
    image_type,
    screenshot_index,
    is_thumbnail,
    output_dir,
):
    if image_type == 'screenshot':
        return get_screenshot_file_name(
            app_id,
            screenshot_index,
            is_thumbnail,
            output_dir,
        )
    if image_type == 'background':
        return get_background_file_name(app_id, output_dir)
    if image_type == 'banner':
        return get_banner_file_name(app_id, output_dir)
    raise ValueError(f'Unsupported image type: {image_type}')


async def write_response(response, output_path):
    content = await response.read()
    temporary_path = output_path.with_name(output_path.name + '.part')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with aiofiles.open(temporary_path, mode='wb') as f:
            await f.write(content)
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


async def download_with_retries(session, url, output_path, retries):
    for attempt in range(retries + 1):
        try:
            async with session.get(url) as response:
                if response.status == 200:
                    await write_response(response, output_path)
                    return True
                should_retry = response.status in RETRYABLE_STATUS_CODES

            if not should_retry or attempt == retries:
                return False
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            if attempt == retries:
                return False

        await asyncio.sleep(2**attempt)

    return False


async def download_one(session, semaphore, app_id, url, output_path, retries):
    async with semaphore:
        downloaded = await download_with_retries(
            session,
            url,
            output_path,
            retries,
        )

    if downloaded:
        print(f'Downloaded {output_path} for appID {app_id}.')
    else:
        print(f'Image for appID {app_id} could not be downloaded.')

    return downloaded


async def main(
    image_type='banner',
    screenshot_index=0,
    is_thumbnail=True,
    input_dir=None,
    output_dir=None,
    concurrency=5,
    timeout=30,
    retries=2,
):
    if image_type not in ('banner', 'screenshot', 'background'):
        raise ValueError(f'Unsupported image type: {image_type}')
    if screenshot_index < 0:
        raise ValueError('screenshot_index cannot be negative')
    if concurrency < 1:
        raise ValueError('concurrency must be at least 1')
    if timeout <= 0:
        raise ValueError('timeout must be greater than 0')
    if retries < 0:
        raise ValueError('retries cannot be negative')

    jobs = []
    skipped = 0

    for app_id in sorted(get_app_ids(input_dir), key=int):
        image_file_name = get_image_file_name_for_type(
            app_id,
            image_type,
            screenshot_index,
            is_thumbnail,
            output_dir,
        )
        output_path = Path(image_file_name)

        if output_path.exists():
            skipped += 1
            continue

        try:
            app_details = get_app_details(app_id, input_dir)
            if app_details['type'] != 'game':
                skipped += 1
                continue
            image_url = get_image_url(
                app_details,
                image_type,
                screenshot_index,
                is_thumbnail,
            )
        except (FileNotFoundError, json.JSONDecodeError, KeyError, IndexError, TypeError):
            skipped += 1
            continue

        jobs.append((app_id, image_url, output_path))

    if not jobs:
        return {'downloaded': 0, 'skipped': skipped, 'failed': 0}

    semaphore = asyncio.Semaphore(concurrency)
    client_timeout = aiohttp.ClientTimeout(total=timeout)

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        results = await asyncio.gather(
            *(
                download_one(
                    session,
                    semaphore,
                    app_id,
                    image_url,
                    output_path,
                    retries,
                )
                for app_id, image_url, output_path in jobs
            ),
        )

    downloaded = sum(results)
    return {
        'downloaded': downloaded,
        'skipped': skipped,
        'failed': len(results) - downloaded,
    }


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return parsed


def non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('cannot be negative')
    return parsed


def positive_float(value):
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('must be greater than 0')
    return parsed


def build_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help='directory containing successful_appIDs.txt and appdetails/ (default: data)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help='directory for downloaded images (default: data)',
    )
    parser.add_argument(
        '--image-type',
        choices=('banner', 'screenshot', 'background'),
        default='banner',
    )
    parser.add_argument('--screenshot-index', type=non_negative_int, default=0)
    parser.add_argument(
        '--full-screenshot',
        action='store_true',
        help='download the full screenshot instead of its thumbnail',
    )
    parser.add_argument('--concurrency', type=positive_int, default=5)
    parser.add_argument('--timeout', type=positive_float, default=30)
    parser.add_argument('--retries', type=non_negative_int, default=2)
    return parser


def cli(argv=None):
    args = build_argument_parser().parse_args(argv)
    summary = asyncio.run(
        main(
            image_type=args.image_type,
            screenshot_index=args.screenshot_index,
            is_thumbnail=not args.full_screenshot,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            concurrency=args.concurrency,
            timeout=args.timeout,
            retries=args.retries,
        ),
    )
    print(
        'Downloaded {downloaded}; skipped {skipped}; failed {failed}.'.format(
            **summary,
        ),
    )
    return 1 if summary['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(cli())
