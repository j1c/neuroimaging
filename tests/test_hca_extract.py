"""Run with: PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from neuroimaging import FREESURFER_FILES, SUBJECT_FILES
from neuroimaging.hca_extract import extract_subject


class ExtractionTest(unittest.TestCase):
    def test_selection_layout_and_failure(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            destination = source / 'output'
            root = 'HCA6000030_V1_MR'
            packages = {
                'DiffusionRecommended': [p for p in SUBJECT_FILES if p.startswith('T1w/Diffusion/')],
                'StructuralRecommended': [p for p in SUBJECT_FILES if not p.startswith('T1w/Diffusion/')],
                'StructuralExtended': [f'T1w/{root}/{p}' for p in FREESURFER_FILES],
            }
            for package, paths in packages.items():
                with ZipFile(source / f'{root}_{package}.zip', 'w') as archive:
                    for path in paths:
                        archive.writestr(f'{root}/{path}', path.encode())
                    archive.writestr(f'{root}/unneeded.txt', b'skip')
            target = extract_subject(source, destination, 'HCA6000030_V1')
            expected = set(SUBJECT_FILES) | {f'T1w/6000030/{p}' for p in FREESURFER_FILES}
            self.assertEqual({str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}, expected)
            self.assertEqual((target / 'T1w/6000030/mri/brain.mgz').read_text(), f'T1w/{root}/mri/brain.mgz')
            with self.assertRaises(FileExistsError):
                extract_subject(source, destination, 'HCA6000030_V1')
            with self.assertRaises(ValueError):
                extract_subject(source, destination, '../bad')
            with ZipFile(source / f'{root}_StructuralRecommended.zip', 'w'):
                pass
            with self.assertRaises(KeyError):
                extract_subject(source, source / 'incomplete', 'HCA6000030_V1')
            self.assertFalse((source / 'incomplete/6000030').exists())
