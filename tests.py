import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
import numpy as np

import download_steam_banners as downloader
from batch_resize_images import center_crop


class FakeResponse:
    def __init__(self, status=200, content=b''):
        self.status = status
        self.content = content
        self.session = None

    async def __aenter__(self):
        self.session.active += 1
        self.session.max_active = max(
            self.session.max_active,
            self.session.active,
        )
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        self.session.active -= 1

    async def read(self):
        await asyncio.sleep(0)
        return self.content


class FakeSession:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []
        self.active = 0
        self.max_active = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    def get(self, url):
        self.calls.append(url)
        response = self.responses[url]
        if isinstance(response, list):
            response = response.pop(0)
        if isinstance(response, Exception):
            raise response
        response.session = self
        return response


class CenterCropTests(unittest.TestCase):
    def test_default_crop_is_centered_square(self):
        image = np.arange(24).reshape(4, 6)

        cropped = center_crop(image)

        np.testing.assert_array_equal(cropped, image[:, 1:5])

    def test_explicit_crop_supports_color_images(self):
        image = np.arange(4 * 6 * 3).reshape(4, 6, 3)

        cropped = center_crop(image, new_width=2, new_height=2)

        np.testing.assert_array_equal(cropped, image[1:3, 2:4, :])


class DownloaderTestCase:
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.input_dir = self.root / 'input'
        self.output_dir = self.root / 'output'
        (self.input_dir / 'appdetails').mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_app_ids(self, *app_ids):
        content = '\n'.join(app_ids)
        (self.input_dir / 'successful_appIDs.txt').write_text(
            content,
            encoding='utf8',
        )

    def write_app_details(self, app_id, **overrides):
        app_details = {
            'type': 'game',
            'header_image': f'https://images.test/{app_id}/banner.jpg',
            'background': f'https://images.test/{app_id}/background.jpg',
            'screenshots': [
                {
                    'path_thumbnail': f'https://images.test/{app_id}/thumb.jpg',
                    'path_full': f'https://images.test/{app_id}/full.jpg',
                },
            ],
        }
        app_details.update(overrides)
        filename = self.input_dir / 'appdetails' / f'appID_{app_id}.json'
        filename.write_text(json.dumps(app_details), encoding='utf8')
        return app_details


class DownloaderHelperTests(DownloaderTestCase, unittest.TestCase):
    def test_app_ids_ignore_blank_lines(self):
        self.write_app_ids('20', '', '3', '   ')

        app_ids = downloader.get_app_ids(self.input_dir)

        self.assertEqual(app_ids, {'20', '3'})

    def test_app_details_are_read_from_input_dir(self):
        expected = self.write_app_details('20', name='Example')

        app_details = downloader.get_app_details('20', self.input_dir)

        self.assertEqual(app_details, expected)

    def test_image_file_names_use_output_dir(self):
        banner = downloader.get_banner_file_name('20', self.output_dir)
        thumbnail = downloader.get_screenshot_file_name(
            '20',
            screenshot_index=2,
            output_dir=self.output_dir,
        )
        full = downloader.get_screenshot_file_name(
            '20',
            screenshot_index=2,
            is_thumbnail=False,
            output_dir=self.output_dir,
        )
        background = downloader.get_background_file_name('20', self.output_dir)

        self.assertEqual(banner, str(self.output_dir / '20.jpg'))
        self.assertEqual(
            thumbnail,
            str(self.output_dir / 'screenshot_2_thumbnail' / '20.jpg'),
        )
        self.assertEqual(
            full,
            str(self.output_dir / 'screenshot_2' / '20.jpg'),
        )
        self.assertEqual(
            background,
            str(self.output_dir / 'background' / '20.jpg'),
        )

    def test_image_url_selection(self):
        app_details = self.write_app_details('20')

        self.assertEqual(
            downloader.get_image_url(app_details, 'banner', 0, True),
            app_details['header_image'],
        )
        self.assertEqual(
            downloader.get_image_url(app_details, 'background', 0, True),
            app_details['background'],
        )
        self.assertEqual(
            downloader.get_image_url(app_details, 'screenshot', 0, True),
            app_details['screenshots'][0]['path_thumbnail'],
        )
        self.assertEqual(
            downloader.get_image_url(app_details, 'screenshot', 0, False),
            app_details['screenshots'][0]['path_full'],
        )
        with self.assertRaises(ValueError):
            downloader.get_image_url(app_details, 'unknown', 0, True)


class DownloaderTests(DownloaderTestCase, unittest.IsolatedAsyncioTestCase):
    async def test_main_downloads_concurrently_and_skips_existing_files(self):
        self.write_app_ids('1', '2', '3')
        for app_id in ('1', '2', '3'):
            self.write_app_details(app_id)
        self.output_dir.mkdir()
        (self.output_dir / '2.jpg').write_bytes(b'existing')
        session = FakeSession(
            {
                'https://images.test/1/banner.jpg': FakeResponse(content=b'one'),
                'https://images.test/3/banner.jpg': FakeResponse(content=b'three'),
            },
        )

        with patch.object(
            downloader.aiohttp,
            'ClientSession',
            return_value=session,
        ):
            summary = await downloader.main(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                concurrency=2,
                retries=0,
            )

        self.assertEqual(
            summary,
            {'downloaded': 2, 'skipped': 1, 'failed': 0},
        )
        self.assertEqual((self.output_dir / '1.jpg').read_bytes(), b'one')
        self.assertEqual((self.output_dir / '2.jpg').read_bytes(), b'existing')
        self.assertEqual((self.output_dir / '3.jpg').read_bytes(), b'three')
        self.assertEqual(session.max_active, 2)
        self.assertNotIn('https://images.test/2/banner.jpg', session.calls)
        self.assertEqual(list(self.output_dir.rglob('*.part')), [])

    async def test_main_retries_retryable_http_status(self):
        self.write_app_ids('1')
        self.write_app_details('1')
        url = 'https://images.test/1/banner.jpg'
        session = FakeSession(
            {
                url: [
                    FakeResponse(status=503),
                    FakeResponse(content=b'recovered'),
                ],
            },
        )
        sleep = AsyncMock()

        with (
            patch.object(downloader.aiohttp, 'ClientSession', return_value=session),
            patch.object(downloader.asyncio, 'sleep', sleep),
        ):
            summary = await downloader.main(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                retries=1,
            )

        self.assertEqual(summary['downloaded'], 1)
        self.assertEqual(summary['failed'], 0)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual((self.output_dir / '1.jpg').read_bytes(), b'recovered')
        sleep.assert_any_await(1)

    async def test_main_retries_network_errors(self):
        self.write_app_ids('1')
        self.write_app_details('1')
        url = 'https://images.test/1/banner.jpg'
        session = FakeSession(
            {
                url: [
                    aiohttp.ClientError('connection failed'),
                    FakeResponse(content=b'recovered'),
                ],
            },
        )

        with (
            patch.object(downloader.aiohttp, 'ClientSession', return_value=session),
            patch.object(downloader.asyncio, 'sleep', AsyncMock()),
        ):
            summary = await downloader.main(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                retries=1,
            )

        self.assertEqual(summary['downloaded'], 1)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual((self.output_dir / '1.jpg').read_bytes(), b'recovered')

    async def test_main_does_not_retry_permanent_http_errors(self):
        self.write_app_ids('1')
        self.write_app_details('1')
        url = 'https://images.test/1/banner.jpg'
        session = FakeSession({url: FakeResponse(status=404)})

        with patch.object(downloader.aiohttp, 'ClientSession', return_value=session):
            summary = await downloader.main(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                retries=3,
            )

        self.assertEqual(
            summary,
            {'downloaded': 0, 'skipped': 0, 'failed': 1},
        )
        self.assertEqual(len(session.calls), 1)
        self.assertFalse((self.output_dir / '1.jpg').exists())
        self.assertEqual(list(self.output_dir.rglob('*.part')), [])

    async def test_main_skips_missing_screenshot_metadata(self):
        self.write_app_ids('1')
        self.write_app_details('1', screenshots=[])

        summary = await downloader.main(
            image_type='screenshot',
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(
            summary,
            {'downloaded': 0, 'skipped': 1, 'failed': 0},
        )
        self.assertFalse(self.output_dir.exists())

    async def test_main_validates_options(self):
        for options in (
            {'image_type': 'unknown'},
            {'screenshot_index': -1},
            {'concurrency': 0},
            {'timeout': 0},
            {'retries': -1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await downloader.main(**options)


class CommandLineTests(unittest.TestCase):
    def test_parser_accepts_path_and_download_options(self):
        args = downloader.build_argument_parser().parse_args(
            [
                '--input-dir',
                'metadata',
                '--output-dir',
                'images',
                '--image-type',
                'screenshot',
                '--screenshot-index',
                '2',
                '--full-screenshot',
                '--concurrency',
                '3',
                '--timeout',
                '10.5',
                '--retries',
                '4',
            ],
        )

        self.assertEqual(args.input_dir, Path('metadata'))
        self.assertEqual(args.output_dir, Path('images'))
        self.assertEqual(args.image_type, 'screenshot')
        self.assertEqual(args.screenshot_index, 2)
        self.assertTrue(args.full_screenshot)
        self.assertEqual(args.concurrency, 3)
        self.assertEqual(args.timeout, 10.5)
        self.assertEqual(args.retries, 4)

    def test_parser_rejects_invalid_concurrency(self):
        parser = downloader.build_argument_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(['--concurrency', '0'])


if __name__ == '__main__':
    unittest.main()
