from io import BytesIO
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw, ImageOps

import test_m1 as harness
from shaft_preview import render_shaft_preview


def scene():
    source = Image.new("RGBA", (200, 300), "skyblue")
    drawing = ImageDraw.Draw(source)
    drawing.rectangle((16, 0, 22, 299), fill="white")
    drawing.line((132, 10, 63, 262), fill="#81451c", width=6)
    person = Image.new("RGBA", source.size)
    ImageDraw.Draw(person).rectangle((87, 119, 152, 167), fill="#e1939e")
    return Image.alpha_composite(source, person), person


class ShaftPreviewTests(harness.PluginFixture):
    def test_finds_mirrored_shaft_and_excludes_parallel_scenery(self):
        source, person = scene()
        result = render_shaft_preview(ImageOps.mirror(source), ImageOps.mirror(person))
        for x, y in [(116, 68), (77, 212), (106, 135)]:
            self.assertEqual(result.getpixel((199-x, y)), source.getpixel((x, y)))
        for x, y in [(18, 40), (55, 290), (77, 60)]:
            self.assertEqual(result.getpixel((199-x, y))[3], 0)
        with self.assertRaisesRegex(ValueError, "直伞杆"):
            render_shaft_preview(Image.new("RGBA", source.size, "white"), person)

    async def test_reply_without_token_uses_only_matching_archived_cutout(self):
        source, protected = scene()
        img = self.plugin.store.images.parent / "input.png"
        source.save(img)
        prior = harness.Event(message_id="masked")
        prior.components = [harness.Reply([harness.ChatImage(img)])]
        buf = BytesIO()
        protected.save(buf, "PNG")
        with patch.object(self.main, "remove_background", new=AsyncMock(
            return_value={role: buf.getvalue() for role in ("masked", "blend", "generated")}
        )) as director:
            await self.plugin.nai_remove_background(prior)
            self.plugin.token = ""
            event = harness.Event(message_id="offline-shaft")
            event.components = prior.components
            self.assertFalse([m async for m in self.plugin.shaft_preview_command(event)])
            row = self.plugin.store.get_for_message(event.unified_msg_origin, event.get_sender_id(), "offline-shaft")
            self.assertEqual((row["status"], row["payload"]["action"]), ("succeeded", "shaft-preview"))
            self.assertEqual(self.plugin.store.get_source(row["run_id"])["asset_id"], row["payload"]["image"])
            with Image.open(BytesIO(event.sent[0][0])) as out:
                self.assertEqual(out.getpixel((77, 212)), source.getpixel((77, 212)))
            again = [m async for m in self.plugin.shaft_preview_command(event)]
            self.assertEqual(len(again), 1)
            other = harness.Event(message_id="other")
            other.unified_msg_origin = "other-chat"
            other.components = prior.components
            refused, = [m async for m in self.plugin.shaft_preview_command(other)]
            self.assertIn("已有的 NAI Masked", str(refused))
            director.assert_awaited_once()
            self.upstream.assert_not_awaited()

