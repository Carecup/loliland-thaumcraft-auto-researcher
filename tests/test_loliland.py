import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from logic import Loliland as ll


class LolilandTests(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new('RGB', (1352, 985), (57, 61, 69))
        self.draw = ImageDraw.Draw(self.frame)

    def note(self, point):
        x, y = point
        self.draw.rectangle((x-18, y-25, x+18, y+25), fill=(208, 168, 101))

    def test_dark_aspects_with_counters(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        for name in ('tenebrae', 'perditio'):
            with self.subTest(name=name):
                tile = Image.new('RGB', (56, 56), (67, 71, 82))
                with Image.open(ROOT / 'images/color' / (name + '.png')) as image:
                    icon = image.convert('RGBA').resize(tile.size)
                tile.paste(icon, mask=icon.getchannel('A'))
                ImageDraw.Draw(tile).text((25, 40), '992', fill='white')
                self.assertEqual(icons.identify(tile, listing=True), name)

    def test_all_notes(self):
        with self.assertRaises(ll.StopBatch):
            ll.queue(self.frame, None)
        self.note(ll.PAPER)
        self.note(ll.slot(4))
        self.note(ll.slot(26))
        with patch.object(ll, 'item', side_effect=lambda f, pos:
                          'solved' if pos == ll.slot(2) else 'other' if pos == ll.slot(3)
                          else 'note' if pos in (ll.PAPER, ll.slot(4), ll.slot(26)) else 'empty'):
            self.assertEqual(ll.queue(self.frame, None), [(0, True), (4, False), (26, False)])

    def test_placement_retries_do_not_drag_twice(self):
        import loliland as ui
        table = ui.Table.__new__(ui.Table)
        table.fast, table.window, table.stopped = True, None, [False]
        table.x, table.y, table.scale = 0, 0, 1
        table.frame = Mock(return_value=self.frame)
        table.icons = Mock()
        with patch.object(ui, 'mouse') as mouse, patch.object(ui.time, 'sleep') as sleep, \
             patch.object(ui, 'findAspect', return_value=(200, 200)), patch.object(ui, 'item', return_value='note'):
            for success in (True, False):
                mouse.reset_mock()
                sleep.reset_mock()
                table.icons.confirmsPlacement.side_effect = [False]*10 + [success]
                if success:
                    table.place('arbor', (952, 481), 55)
                else:
                    with self.assertRaises(ll.StopBatch):
                        table.place('arbor', (952, 481), 55)
                self.assertEqual(sum(c.args == (1,) for c in sleep.call_args_list), 2)
                mouse.press.assert_called_once()
                mouse.release.assert_called_once()

    def test_linked_icons(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        before = Image.new('RGB', (32, 32), (92, 96, 110))
        for name in ('vacuos', 'permutatio', 'tenebrae', 'perditio', 'aqua', None):
            tile = before.copy()
            if name:
                with Image.open(ROOT / 'images/color' / (name + '.png')) as image:
                    icon = image.convert('RGBA')
                tile.paste(icon, (1, 0), icon.getchannel('A'))
            ImageDraw.Draw(tile).line((0, 7, 31, 25), fill=(99, 207, 255), width=2)
            self.assertEqual(icons.linkedIcon(tile), name if name in ('vacuos', 'permutatio') else None, name)
            self.assertEqual(icons.confirmsPlacement(before, tile, 'vacuos'), name == 'vacuos', name)

    def test_dim_offset_alienis(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        before = Image.new('RGB', (32, 32), (90, 94, 110))
        with Image.open(ROOT / 'images/color/alienis.png') as image:
            icon = image.convert('RGBA').resize((30, 30))
        full = before.copy()
        full.paste(icon, (2, 0), icon.getchannel('A'))
        tile = Image.blend(before, full, .25)
        self.assertEqual(icons.faintIcon(tile), 'alienis')
        self.assertTrue(icons.confirmsPlacement(before, tile, 'alienis'))
        self.assertFalse(icons.confirmsPlacement(before, tile, 'perditio'))

    def test_clipped_alienis(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        base = Image.new('RGB', (48, 48), (90, 94, 110))
        point = (21, 26)
        before = ll.crop(base, point, 30)
        for name in ('alienis', 'perditio', 'vacuos'):
            with Image.open(ROOT / 'images/color' / (name + '.png')) as image:
                icon = image.convert('RGBA').resize((30, 30))
            full = base.copy()
            full.paste(icon, (9, 9), icon.getchannel('A'))
            frame = Image.blend(base, full, .35)
            tile = ll.crop(frame, point, 30)
            self.assertEqual(icons.offsetAlienis(frame, point, 30), name == 'alienis')
            self.assertEqual(icons.confirmsPlacement(before, tile, 'alienis', frame, point), name == 'alienis')

    def test_inventory(self):
        for i in range(27):
            self.note(ll.slot(i))
        self.assertEqual(ll.queue(self.frame, 27), [(i, False) for i in range(27)])
        self.note(ll.PAPER)
        with self.assertRaises(ll.StopBatch):
            ll.queue(self.frame, 27)
        with self.assertRaises(ll.StopBatch):
            ll.slot(27)

    def test_batch_with_inserted_note(self):
        self.note(ll.PAPER)
        for i in range(1, 27):
            self.note(ll.slot(i))
        table = Mock(stopped=[False])
        table.frame.return_value = self.frame
        def transfer(source, dest):
            x, y = source
            self.draw.rectangle((x-28, y-28, x+28, y+28), fill=(57, 61, 69))
            self.note(dest)
        table.transfer.side_effect = transfer
        with patch.object(ll, 'solution', return_value=(69.5, {}, {(0, 0): 'ordo'})):
            ll.runBatch(table, 27, lambda _: None)
        self.assertEqual(table.verify.call_count, 27)
        self.assertEqual(table.place.call_count, 27)
        self.assertEqual(table.transfer.call_count, 53)
        self.assertEqual([c.args[1] for c in table.transfer.call_args_list if c.args[0] == ll.PAPER],
                         [ll.slot(i) for i in range(27)])

    def test_no_return_when_not_solved(self):
        self.note(ll.PAPER)
        table = Mock(stopped=[False])
        table.frame.return_value = self.frame
        table.verify.side_effect = ll.StopBatch('unfinished')
        with patch.object(ll, 'solution', return_value=(69.5, {}, {(0, 0): 'ordo'})):
            with self.assertRaises(ll.StopBatch):
                ll.runBatch(table, 1, lambda _: None)
        table.transfer.assert_not_called()

    def test_not_enough_notes(self):
        self.note(ll.slot(23))
        self.assertEqual(ll.queue(self.frame, 1), [(23, False)])
        with self.assertRaises(ll.StopBatch):
            ll.queue(self.frame, 2)

    def test_unknown_screen(self):
        with self.assertRaises(ll.StopBatch):
            ll.locate(self.frame)

    def test_faint_placement_requires_matching_aspect(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        for background in ((91, 95, 105), (199, 166, 109)):
            before = Image.new('RGB', (40, 40), background)
            ImageDraw.Draw(before).arc((10, 10, 27, 27), 0, 270, fill=(133, 118, 97), width=1)
            for name in ('ordo', 'ignis', 'perditio', 'praecantatio'):
                with self.subTest(background=background, name=name):
                    icon = Image.open(ROOT / 'images' / 'color' / (name + '.png')).convert('RGBA')
                    icon = icon.resize(before.size)
                    full = before.copy()
                    full.paste(icon, mask=icon.getchannel('A'))
                    faint = Image.blend(before, full, .08 if name == "ordo" else .11)
                    self.assertNotEqual(icons.identify(faint), name)
                    self.assertTrue(icons.confirmsPlacement(before, faint, name))
                    wrong = 'ignis' if name == 'ordo' else 'ordo'
                    self.assertFalse(icons.confirmsPlacement(before, faint, wrong))
                    self.assertFalse(icons.confirmsPlacement(before, before, name))
                    lit = before.point(lambda value: value + 3)
                    self.assertFalse(icons.confirmsPlacement(before, lit, name))

    def test_grid_requires_spirals_not_paper_texture(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        pitch = 69.5
        glyph = Image.open(ROOT / 'images' / 'loliland_free_cell.png').convert('RGB').resize((38, 38))
        fake = Image.new('RGB', (38, 38), (75, 78, 84))
        # This textured patch passes the old generic contrast/edge test.
        for x in range(0, 38, 3):
            ImageDraw.Draw(fake).line((x, 0, x, 37), fill=(69, 71, 78))
        hole = (0, 0)
        expected = {(0, -1), (1, 0), (1, 1), (-1, 0), (-1, 1), (0, 1)}
        self.assertFalse(icons.isFreeCell(fake))
        for coord, tile in [(p, glyph) for p in expected] + [(hole, fake)]:
            x, y = ll.hexPoint(coord, pitch)
            self.frame.paste(tile, (x - 19, y - 19))
        # Two bright starting aspects and a straight high-contrast panel edge.
        anchors = {(0, -2), (0, 2)}
        for coord in anchors:
            x, y = ll.hexPoint(coord, pitch)
            self.draw.ellipse((x-10, y-10, x+10, y+10), fill=(208, 168, 101))
        x, y = ll.hexPoint((0, 3), pitch)
        self.draw.rectangle((x-21, y, x+21, y+20), fill=(130, 135, 140))
        with patch.object(icons, 'identify', return_value='ordo'):
            result_pitch, known, free = ll.readBoard(self.frame, icons)
        self.assertEqual(result_pitch, pitch)
        self.assertEqual(set(known), anchors)
        self.assertEqual(free, expected)

    def test_eight_aspects_with_blocked_center(self):
        ll.loadRecipes(ROOT)
        known = {(1, -3): 'perfodio', (-4, -1): 'sensus', (-1, 4): 'lucrum',
                 (-2, -3): 'terra', (4, -2): 'messis', (4, 1): 'meto',
                 (2, 3): 'metallum', (-4, 2): 'ignis'}
        holes = {(-3, 2), (-1, -3), (0, 0), (0, 1), (2, -1), (2, 2), (3, 2), (4, -1)}
        free = ll.cells(4) - holes - known.keys()
        moves = ll.growLinks(known, free, [False])
        self.assertTrue(moves.keys() <= free)
        self.assertTrue(ll.connected(known | moves))
        with self.assertRaises(ll.StopBatch):
            ll.growLinks(known, free, [True])

    def test_known_solution(self):
        icons = ll.Icons(ROOT, ll.loadRecipes(ROOT))
        self.assertTrue(ll.connected({(-2, 1): 'ignis', (-1, 1): 'potentia', (0, 0): 'ignis',
                                      (1, 0): 'potentia', (2, -1): 'praecantatio'}))
        self.assertFalse(ll.connected({(-2, 1): 'ignis', (2, -1): 'praecantatio'}))
        self.assertIsNone(ll.findAspect(self.frame, icons, 'perditio'))
